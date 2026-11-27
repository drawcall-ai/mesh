import { bvhOf, type BVH } from "./bvh.ts";
import type { LightData } from "@drawcall/merge";
import type { Occluders } from "./occluders.ts";

/** Rays per point, cosine-weighted over the hemisphere around its normal, by default. */
const RAYS = 128;
/** Points per dispatch, so that no single dispatch runs long enough for a GPU watchdog to reset the device. */
const CHUNK = 1 << 16;
/** Points per set of GPU buffers, which bounds the memory a trace takes. */
const CALL = 1 << 20;
/** The share of a point's rays meeting a back face first past which it lies inside a solid, hidden. */
const HIDDEN = 0.5;
const WORKGROUP = 64;
/** Shadow rays per light and point, over the lamp's ball. */
const SHADOWS = 4;

const SHADER = /* wgsl */ `
// Mode 0 traces AO, adding, with bounce set, the sky light each ray brings back off what it meets; modes 1 to 3 the
// irradiance of the lights, 1 direct, 2 bounced off what each ray meets, 3 both.
struct Params { first: u32, count: u32, radius: f32, offset: f32, lights: u32, mode: u32, near: f32, bounce: u32, lamp: f32, rays: u32 }

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bounds: array<f32>;
@group(0) @binding(2) var<storage, read> links: array<u32>;
@group(0) @binding(3) var<storage, read> triangles: array<f32>;
@group(0) @binding(4) var<storage, read> points: array<f32>;
@group(0) @binding(5) var<storage, read_write> traced: array<vec4f>;
// Per triangle in leaf order its diffuse colour and its coverage; per light four vec4s: position and distance, colour
// and decay, the way a spot light points and its outer cone's cosine (-2 for a point light), its inner cone's.
@group(0) @binding(6) var<storage, read> shades: array<vec4f>;
@group(0) @binding(7) var<storage, read> lights: array<vec4f>;
// Per triangle in leaf order and side, front then back, the light it gathered: the lights' irradiance, and its sky AO.
@group(0) @binding(8) var<storage, read> gathered: array<vec4f>;

fn vertex(t: u32, c: u32) -> vec3f {
  let i = 9u * t + 3u * c;
  return vec3f(triangles[i], triangles[i + 1u], triangles[i + 2u]);
}

// The distance along the ray to node n's box, or a miss as a distance past tmax.
fn box(n: u32, origin: vec3f, inverse: vec3f, tmax: f32) -> f32 {
  let i = 6u * n;
  let a = (vec3f(bounds[i], bounds[i + 1u], bounds[i + 2u]) - origin) * inverse;
  let b = (vec3f(bounds[i + 3u], bounds[i + 4u], bounds[i + 5u]) - origin) * inverse;
  let near = max(max(min(a.x, b.x), min(a.y, b.y)), max(min(a.z, b.z), 0.0));
  let far = min(min(max(a.x, b.x), max(a.y, b.y)), min(max(a.z, b.z), tmax));
  return select(tmax + 1.0, near, near <= far);
}

// The distance along the ray to triangle t, from either side, or a miss as a distance past tmax, and whether the ray
// meets its back (Möller–Trumbore).
fn triangle(t: u32, origin: vec3f, direction: vec3f, tmax: f32) -> vec2f {
  let a = vertex(t, 0u);
  let ab = vertex(t, 1u) - a;
  let ac = vertex(t, 2u) - a;
  let p = cross(direction, ac);
  let det = dot(ab, p);
  if (abs(det) < 1e-12) { return vec2f(tmax + 1.0, 0.0); }
  let s = origin - a;
  let u = dot(s, p) / det;
  let q = cross(s, ab);
  let v = dot(direction, q) / det;
  let d = dot(ac, q) / det;
  return vec2f(select(tmax + 1.0, d, u >= 0.0 && v >= 0.0 && u + v <= 1.0 && d > 0.0), select(0.0, 1.0, det < 0.0));
}

// Whether the ray of key ray stops at triangle t: always where it is whole, else as often as its coverage, as a
// triangle cut out by alpha testing stops rays where it is opaque.
fn stops(t: u32, ray: vec2u) -> bool {
  let share = abs(shades[t].w);
  return share >= 1.0 || f32(hash(vec3u(ray, t)) >> 8u) < share * 16777216.0;
}

// The distance to the nearest triangle along the ray of key ray within tmax that stops it, or tmax + 1 for none,
// whether the ray meets its back, and the triangle.
fn nearest(origin: vec3f, direction: vec3f, tmax: f32, ray: vec2u) -> vec3f {
  let inverse = 1.0 / direction;
  var best = vec3f(tmax + 1.0, 0.0, 0.0);
  var stack: array<u32, 64>;
  var top = 1u;
  stack[0] = 0u;
  while (top > 0u) {
    top -= 1u;
    let n = stack[top];
    if (box(n, origin, inverse, min(best.x, tmax)) > min(best.x, tmax)) { continue; }
    let count = links[2u * n + 1u];
    if (count > 0u) {
      let first = links[2u * n];
      for (var t = first; t < first + count; t++) {
        let hit = triangle(t, origin, direction, tmax);
        // The back of a double-sided triangle is in view, not the inside of a solid.
        if (hit.x < best.x && stops(t, ray)) { best = vec3f(hit.x, select(0.0, hit.y, shades[t].w > 0.0), bitcast<f32>(t)); }
      }
    } else {
      stack[top] = links[2u * n];
      stack[top + 1u] = n + 1u;
      top += 2u;
    }
  }
  return best;
}

// PCG3D, a hash of three integers to well-mixed bits.
fn hash(input: vec3u) -> u32 {
  var v = input * 1664525u + 1013904223u;
  v.x += v.y * v.z;
  v.y += v.z * v.x;
  v.z += v.x * v.y;
  v ^= v >> vec3u(16u);
  v.x += v.y * v.z;
  v.y += v.z * v.x;
  v.z += v.x * v.y;
  return v.x ^ v.y ^ v.z;
}

// The irradiance of the lights at point p of normal n, each as three lights a surface, where nothing comes between,
// none counted nearer than near.
fn direct(p: vec3f, n: vec3f, ray: vec2u, near: f32) -> vec3f {
  var irradiance = vec3f(0.0);
  for (var l = 0u; l < params.lights; l++) {
    let at = lights[4u * l];
    let color = lights[4u * l + 1u];
    let spot = lights[4u * l + 2u];
    let to = at.xyz - p;
    let d = length(to);
    let lit = dot(n, to / d);
    var falloff = 1.0 / max(pow(max(d, near), color.w), 0.01);
    if (at.w > 0.0) { falloff *= pow(saturate(1.0 - pow(d / at.w, 4.0)), 2.0); }
    if (spot.w > -1.5) { falloff *= smoothstep(spot.w, lights[4u * l + 3u].x, dot(-to / d, spot.xyz)); }
    // A light too faint to show casts no shadow rays.
    let reaching = color.rgb * falloff * lit;
    if (lit <= 0.0 || max(reaching.r, max(reaching.g, reaching.b)) < 1e-4) { continue; }
    // A lamp is a ball params.lamp across, not a point: its shadows soften, sampled at SHADOWS points over it.
    var seen = 0.0;
    for (var s = 0u; s < ${SHADOWS}u; s++) {
      let bits = vec3f(vec3u(hash(vec3u(ray, s)), hash(vec3u(ray.yx, s + 7u)), hash(vec3u(ray + 3u, s))) >> vec3u(8u)) / 16777216.0;
      let toward = at.xyz + (bits - 0.5) * params.lamp - p;
      let far = length(toward);
      seen += select(1.0, 0.0, nearest(p, toward / far, far * 0.999, vec2u(ray.x, ray.y * ${SHADOWS}u + s)).x <= far * 0.999);
    }
    irradiance += reaching * seen / ${SHADOWS}.0;
  }
  return irradiance;
}

// Ray r of params.rays over the hemisphere around +z, cosine-weighted: stratified in radius, by a radical inverse in angle.
fn ray(r: u32) -> vec3f {
  let u = (f32(r) + 0.5) / f32(params.rays);
  let angle = f32(reverseBits(r)) * (6.283185307 / 4294967296.0);
  return vec3f(sqrt(u) * cos(angle), sqrt(u) * sin(angle), sqrt(1.0 - u));
}

// What the ray along direction from origin meets within the radius: nothing (0), a surface (1), with the diffuse share
// of the light it gathered on the side met, or the inside of a solid (2).
struct Met { kind: u32, light: vec4f }

fn met(origin: vec3f, direction: vec3f, key: vec2u) -> Met {
  let hit = nearest(origin, direction, params.radius, key);
  if (hit.x > params.radius) { return Met(0u, vec4f(0.0)); }
  if (hit.y > 0.0) { return Met(2u, vec4f(0.0)); }
  let t = bitcast<u32>(hit.z);
  let face = cross(vertex(t, 1u) - vertex(t, 0u), vertex(t, 2u) - vertex(t, 0u));
  let albedo = shades[t].rgb;
  return Met(1u, gathered[2u * t + select(0u, 1u, dot(face, direction) > 0.0)] * vec4f(albedo, dot(albedo, vec3f(1.0 / 3.0))));
}

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= params.count) { return; }
  let i = params.first + id.x;
  let origin = vec3f(points[6u * i], points[6u * i + 1u], points[6u * i + 2u]);
  let normal = vec3f(points[6u * i + 3u], points[6u * i + 4u], points[6u * i + 5u]);
  let helper = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(normal.x) < 0.9);
  // The directions turned about the normal by an angle of the point's position, so that neighbouring points cast
  // different rays: with the same rays everywhere, the AO of a flat surface steps along the outline of what each ray
  // meets. The same point, on charts that share it, turns them alike.
  let angle = f32(hash(vec3u(vec3i(floor(origin * 1024.0)))) >> 8u) * (6.283185307 / 16777216.0);
  let x = normalize(cross(helper, normal));
  let y = cross(normal, x);
  let tangent = cos(angle) * x + sin(angle) * y;
  let bitangent = cross(normal, tangent);
  let frame = mat3x3f(tangent, bitangent, normal);
  if (params.mode > 0u) {
    var bounced = vec3f(0.0);
    if (params.mode >= 2u) {
      for (var r = 0u; r < params.rays; r++) { bounced += met(origin, normalize(frame * ray(r)), vec2u(i, r)).light.rgb; }
    }
    let lit = select(vec3f(0.0), direct(origin, normal, vec2u(i, 0u), params.near), params.mode != 2u);
    traced[i] = vec4f(lit + bounced / f32(params.rays), 0.0);
    return;
  }
  var open = 0.0;
  var back = 0.0;
  for (var r = 0u; r < params.rays; r++) {
    let direction = normalize(frame * ray(r));
    // Open to the sky, or, with bounce, the diffuse share of the sky light a surface met gathered; inside a solid, none.
    let m = met(origin, direction, vec2u(i, r));
    open += select(select(0.0, m.light.a, params.bounce == 1u && m.kind == 1u), 1.0, m.kind == 0u);
    back += select(0.0, 1.0, m.kind == 2u);
  }
  traced[i] = vec4f(open / f32(params.rays), back / f32(params.rays), 0.0, 0.0);
}
`;

/** What a trace computes: AO or light, which `Params` describes in the shader. */
interface Pass {
  mode: number;
  /** Whether AO adds the sky light rays bring back off what they meet. */
  bounce: boolean;
  /** How near a lamp the lit points count it. */
  near: number;
}

/**
 * Traces among occluding triangles on a WebGPU device, from points over the hemisphere around each one's normal: AO,
 * the share of the cosine-weighted hemisphere open to a radius, and the irradiance of lights. Once `gather` has
 * gathered light at every occluder, rays that meet one bring back its diffuse share of it. Until `destroy`.
 */
export class Tracer {
  private readonly pipeline: GPUComputePipeline;
  private readonly bvh: BVH;
  /** The BVH's bounds, links and triangles, the triangles' colours and coverage, the lights, and the light gathered. */
  private readonly scene: GPUBuffer[];
  /** Whether AO adds the sky light gathered. */
  private bounce = false;
  /** Per triangle in leaf order its mean diffuse colour. */
  private readonly reflectance: Float32Array;

  constructor(
    private readonly device: GPUDevice,
    { triangles, coverage, albedo }: Occluders,
    /** How far occluders darken a point and light bounces. */
    private readonly radius: number,
    /** How far off its surface a point traces, so as not to meet its own surface. */
    private readonly offset: number,
    private readonly lights: LightData[] = [],
    /** How far across a lamp is, which softens its shadows. */
    private readonly lamp = 0,
    /** Rays per point. */
    private readonly rays = RAYS,
  ) {
    const bvh = (this.bvh = bvhOf(triangles));
    const shades = new Float32Array(bvh.order.length * 4);
    bvh.order.forEach((t, i) => shades.set([...albedo.subarray(3 * t, 3 * t + 3), coverage[t]], 4 * i));
    this.reflectance = Float32Array.from(bvh.order, (t) => (albedo[3 * t] + albedo[3 * t + 1] + albedo[3 * t + 2]) / 3);
    const lit = lights.flatMap(({ position, color, distance, decay, direction, cone }) => [
      ...[...position, distance, ...color, decay],
      ...[...direction, cone[0], cone[1], 0, 0, 0],
    ]);
    const buffers = [bvh.bounds, bvh.links, bvh.triangles, shades, Float32Array.from(lit), new Float32Array(bvh.order.length * 8)];
    this.scene = buffers.map((data) => {
      // A binding of vec4s takes at least 16 bytes, so a scene without occluders or lights binds zeros.
      const buffer = device.createBuffer({ size: Math.max(16, data.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(buffer, 0, data);
      return buffer;
    });
    this.pipeline = device.createComputePipeline({
      label: "@drawcall/mesh bake",
      layout: "auto",
      compute: { module: device.createShaderModule({ label: "@drawcall/mesh bake", code: SHADER }), entryPoint: "main" },
    });
  }

  /**
   * Gather light at each side of every occluder, at its centre, `bounces` times over, each time adding what rays bring
   * back off the others: the sky's, as AO, where `sky` is set, which every later AO then adds, and the lights', lamps
   * nearer than `near` counted from `near`, as few rays meet a surface right by a lamp, such as its shade, and each
   * would bring back enough to stand out.
   */
  async gather(sky: boolean, bounces: number, near: number): Promise<void> {
    const { triangles } = this.bvh;
    const count = triangles.length / 9;
    const gathered = new Float32Array(count * 8);
    const points = new Float32Array(count * 12);
    for (let t = 0; t < count; t++) {
      const v = (c: number, k: number) => triangles[9 * t + 3 * c + k];
      const [ux, uy, uz, wx, wy, wz] = [0, 1, 2, 0, 1, 2].map((k, i) => v(i < 3 ? 1 : 2, k) - v(0, k));
      const n = [uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx];
      const length = Math.hypot(...n) || 1;
      for (const side of [0, 1])
        for (let k = 0; k < 3; k++) {
          const normal = ((side ? -1 : 1) * n[k]) / length;
          points[12 * t + 6 * side + k] = (v(0, k) + v(1, k) + v(2, k)) / 3 + this.offset * normal;
          points[12 * t + 6 * side + 3 + k] = normal;
        }
    }
    // Each round's light at each side, from the values a trace gives; the last also adds the bounces beyond it, as a
    // geometric series of its own bounce at the surface's reflectance, which white rooms are otherwise short of.
    const store = (values: Float32Array, channels: number[], hidden: boolean, last: boolean) => {
      for (let i = 0; i < 2 * count; i++) {
        const reflectance = Math.min(0.9, this.reflectance[i >> 1]);
        for (const k of channels) {
          const value = hidden && values[4 * i + 1] >= HIDDEN ? 0 : values[4 * i + (k === 3 ? 0 : k)];
          const rest = last ? ((value - gathered[4 * i + k]) * reflectance) / (1 - reflectance) : 0;
          gathered[4 * i + k] = Math.min(k === 3 ? 1 : Infinity, value + rest);
        }
      }
      this.device.queue.writeBuffer(this.scene[5], 0, gathered);
    };
    for (let round = 0; round < bounces; round++) {
      const last = round === bounces - 1 && round > 0;
      if (sky) store(await this.traceAll(points, { mode: 0, bounce: round > 0, near: 0 }), [3], true, last);
      if (this.lights.length) store(await this.traceAll(points, { mode: round > 0 ? 3 : 1, bounce: false, near }), [0, 1, 2], false, last);
    }
    this.bounce = sky;
  }

  /**
   * Per point of `points`, a point of a surface and its unit normal (x, y, z, nx, ny, nz each), the AO of its front
   * and of its back, from 0 (occluded) to 1, or NaN for a side inside a solid, as most of its rays meet back faces
   * first. Points `twoSided` gives are traced from both sides, which a double-sided surface shows; others' backs
   * take their fronts' AO. Once `gather` has gathered the sky's light, it adds what rays bring back, unless `bounce` is false.
   */
  async trace(points: ArrayLike<number>, twoSided: (point: number) => boolean = () => false, bounce = this.bounce): Promise<Float32Array> {
    const count = points.length / 6;
    const { offset } = this;
    // Each side traced as a ray origin off the surface and the side's normal, and where its AO goes.
    const slots: number[] = [];
    const origins = new Float32Array(count * 12);
    for (let i = 0; i < count; i++)
      for (const facing of twoSided(i) ? [1, -1] : [1]) {
        const o = 6 * slots.length;
        for (let k = 0; k < 3; k++) {
          const n = facing * points[6 * i + 3 + k];
          origins[o + k] = points[6 * i + k] + offset * n;
          origins[o + 3 + k] = n;
        }
        slots.push(facing > 0 ? 2 * i : 2 * i + 1);
      }
    const traced = slots.length;
    const rays = await this.traceAll(origins.subarray(0, traced * 6), { mode: 0, bounce, near: 0 });
    const ao = new Float32Array(count * 2);
    slots.forEach((slot, side) => (ao[slot] = rays[4 * side + 1] >= HIDDEN ? NaN : rays[4 * side]));
    for (let i = 0; i < count; i++) if (!twoSided(i)) ao[2 * i + 1] = ao[2 * i];
    return ao;
  }

  /**
   * Per point of `points`, as `trace` takes them, the irradiance of the lights there, red, green and blue, in three's
   * units of a light's colour times its intensity: of what `reaches` it, direct light, light bounced off the occluders'
   * diffuse colours, as many times as `gather` gathered it, or both.
   */
  async light(points: ArrayLike<number>, reaches: "direct" | "bounced" | "both" = "both"): Promise<Float32Array> {
    const origins = Float32Array.from(points, (v, i) => (i % 6 < 3 ? v + this.offset * points[i + 3] : v));
    const rays = await this.traceAll(origins, { mode: { direct: 1, bounced: 2, both: 3 }[reaches], bounce: false, near: 0 });
    return rays.filter((_, i) => i % 4 < 3);
  }

  /** Per ray origin and normal of `points`, four values of `pass`, CALL points at a time. */
  private async traceAll(points: Float32Array, pass: Pass): Promise<Float32Array> {
    const count = points.length / 6;
    const out = new Float32Array(count * 4);
    for (let first = 0; first < count; first += CALL)
      out.set(await this.traceCall(points.slice(first * 6, Math.min(count, first + CALL) * 6), pass), first * 4);
    return out;
  }

  /** Per ray origin and normal of `points`, four values of `pass`, in one set of GPU buffers. */
  private async traceCall(points: Float32Array<ArrayBuffer>, { mode, bounce, near }: Pass): Promise<Float32Array> {
    const { radius } = this;
    const count = points.length / 6;
    if (!count) return new Float32Array(0);
    const { device } = this;
    const input = device.createBuffer({ size: points.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const output = device.createBuffer({ size: count * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const read = device.createBuffer({ size: count * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const params = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    try {
      device.queue.writeBuffer(input, 0, points);
      const [bounds, links, triangles, shades, lights, gathered] = this.scene;
      const group = device.createBindGroup({
        layout: this.pipeline.getBindGroupLayout(0),
        entries: [params, bounds, links, triangles, input, output, shades, lights, gathered].map((buffer, binding) => ({
          binding,
          resource: { buffer },
        })),
      });
      // A submission per chunk, each after its parameters, which the queue writes in order.
      for (let first = 0; first < count; first += CHUNK) {
        const chunk = Math.min(CHUNK, count - first);
        const values = new ArrayBuffer(48);
        new Uint32Array(values, 0, 2).set([first, chunk]);
        new Float32Array(values, 8, 2).set([radius, this.offset]);
        new Uint32Array(values, 16, 2).set([this.lights.length, mode]);
        new Float32Array(values, 24, 1).set([near]);
        new Uint32Array(values, 28, 1).set([bounce ? 1 : 0]);
        new Float32Array(values, 32, 1).set([this.lamp]);
        new Uint32Array(values, 36, 1).set([this.rays]);
        device.queue.writeBuffer(params, 0, values);
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(Math.ceil(chunk / WORKGROUP));
        pass.end();
        if (first + chunk >= count) encoder.copyBufferToBuffer(output, 0, read, 0, count * 16);
        device.queue.submit([encoder.finish()]);
      }
      await read.mapAsync(GPUMapMode.READ);
      return new Float32Array(read.getMappedRange().slice(0));
    } finally {
      for (const buffer of [input, output, read, params]) buffer.destroy();
    }
  }

  destroy(): void {
    for (const buffer of this.scene) buffer.destroy();
  }
}
