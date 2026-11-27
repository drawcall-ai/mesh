import { bvhOf } from "./bvh.ts";
import type { Occluders } from "./occluders.ts";

/** Rays per point, cosine-weighted over the hemisphere around its normal. */
const RAYS = 128;
/** Points per dispatch, so that no single dispatch runs long enough for a GPU watchdog to reset the device. */
const CHUNK = 1 << 16;
/** Points per set of GPU buffers, which bounds the memory a trace takes. */
const CALL = 1 << 20;
/** How far off its surface, as a share of the radius, a point traces, so as not to meet its own surface. */
const OFFSET = 0.0005;
/** The share of a point's rays meeting a back face first past which it lies inside a solid, hidden. */
const HIDDEN = 0.5;
/** AO below which a side is enclosed, as by the inside of a double-sided model turned inside out: a ray in 128 escapes. */
const ENCLOSED = 1 / 128;
const WORKGROUP = 64;

const SHADER = /* wgsl */ `
struct Params { first: u32, count: u32, radius: f32 }

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bounds: array<f32>;
@group(0) @binding(2) var<storage, read> links: array<u32>;
@group(0) @binding(3) var<storage, read> triangles: array<f32>;
@group(0) @binding(4) var<storage, read> points: array<f32>;
@group(0) @binding(5) var<storage, read> directions: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> traced: array<vec2f>;
@group(0) @binding(7) var<storage, read> coverage: array<f32>;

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
  let share = coverage[t];
  return share >= 1.0 || f32(hash(vec3u(ray, t)) >> 8u) < share * 16777216.0;
}

// The distance to the nearest triangle along the ray of key ray within tmax that stops it, or tmax + 1 for none,
// and whether the ray meets its back.
fn nearest(origin: vec3f, direction: vec3f, tmax: f32, ray: vec2u) -> vec2f {
  let inverse = 1.0 / direction;
  var best = vec2f(tmax + 1.0, 0.0);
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
        if (hit.x < best.x && stops(t, ray)) { best = hit; }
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
  var occluded = 0.0;
  var back = 0.0;
  for (var r = 0u; r < ${RAYS}u; r++) {
    let d = directions[r].xyz;
    let direction = normalize(tangent * d.x + bitangent * d.y + normal * d.z);
    let hit = nearest(origin, direction, params.radius, vec2u(i, r));
    if (hit.x <= params.radius) {
      occluded += 1.0;
      back += hit.y;
    }
  }
  traced[i] = vec2f(1.0 - occluded / ${RAYS}.0, back / ${RAYS}.0);
}
`;

/** Cosine-weighted directions over the hemisphere around +z, stratified in radius and by a radical inverse in angle. */
function directions(): Float32Array<ArrayBuffer> {
  const out = new Float32Array(RAYS * 4);
  for (let k = 0; k < RAYS; k++) {
    let inverse = 0;
    for (let b = k, f = 0.5; b; b >>= 1, f *= 0.5) if (b & 1) inverse += f;
    const u = (k + 0.5) / RAYS,
      r = Math.sqrt(u),
      angle = 2 * Math.PI * inverse;
    out.set([r * Math.cos(angle), r * Math.sin(angle), Math.sqrt(1 - u), 0], 4 * k);
  }
  return out;
}

/**
 * Traces ambient occlusion among occluding triangles on a WebGPU device: rays from each point over the hemisphere
 * around its normal, each that meets an occluder within a radius darkening fully, so that AO is the share of the
 * cosine-weighted hemisphere open to the radius. Until `destroy`.
 */
export class Tracer {
  private readonly pipeline: GPUComputePipeline;
  /** The BVH's bounds, links and triangles, the ray directions, and the triangles' coverage in leaf order. */
  private readonly scene: GPUBuffer[];

  constructor(
    private readonly device: GPUDevice,
    { triangles, coverage }: Occluders,
    /** How far occluders darken a point. */
    private readonly radius: number,
  ) {
    const bvh = bvhOf(triangles);
    const upload = (data: Float32Array<ArrayBuffer> | Uint32Array<ArrayBuffer>) => {
      // A storage binding takes at least 4 bytes, so a scene without occluders binds one zero.
      const buffer = device.createBuffer({ size: Math.max(4, data.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(buffer, 0, data);
      return buffer;
    };
    this.scene = [upload(bvh.bounds), upload(bvh.links), upload(bvh.triangles), upload(directions()), upload(Float32Array.from(bvh.order, (t) => coverage[t]))];
    this.pipeline = device.createComputePipeline({
      label: "@drawcall/mesh ao",
      layout: "auto",
      compute: { module: device.createShaderModule({ label: "@drawcall/mesh ao", code: SHADER }), entryPoint: "main" },
    });
  }

  /**
   * Per point of `points`, a point of a surface and its unit normal (x, y, z, nx, ny, nz each), its AO from 0
   * (occluded) to 1, or NaN where it lies inside a solid, as most of its rays meet back faces first. Points
   * `twoSided` gives take the darker AO of their two sides, leaving out a side inside a solid or enclosed, every ray
   * meeting a face, as inside a double-sided model whose normals point inward; with neither side left, they lie inside.
   */
  async trace(points: ArrayLike<number>, twoSided: (point: number) => boolean = () => false): Promise<Float32Array> {
    const count = points.length / 6;
    const offset = this.radius * OFFSET;
    // Each side as a ray origin off the surface, and the side's normal.
    const sides: number[] = [];
    const origins = new Float32Array(count * 12);
    let traced = 0;
    for (let i = 0; i < count; i++)
      for (const facing of twoSided(i) ? [1, -1] : [1]) {
        for (let k = 0; k < 3; k++) {
          const n = facing * points[6 * i + 3 + k];
          origins[6 * traced + k] = points[6 * i + k] + offset * n;
          origins[6 * traced + 3 + k] = n;
        }
        sides.push(i);
        traced++;
      }
    const rays = new Float32Array(traced * 2);
    for (let first = 0; first < traced; first += CALL) rays.set(await this.traceCall(origins.slice(first * 6, Math.min(traced, first + CALL) * 6)), first * 2);
    const ao = new Float32Array(count).fill(NaN);
    sides.forEach((i, side) => {
      const value = rays[2 * side + 1] >= HIDDEN ? NaN : rays[2 * side];
      // A side of a two-sided point counts only where it is neither inside a solid nor enclosed, and the darker counts.
      if (Number.isNaN(value) || (twoSided(i) && value < ENCLOSED)) return;
      ao[i] = Number.isNaN(ao[i]) ? value : Math.min(ao[i], value);
    });
    return ao;
  }

  /** Per ray origin and normal of `points`, its AO and the share of its rays that meet a back face first, in one set of GPU buffers. */
  private async traceCall(points: Float32Array<ArrayBuffer>): Promise<Float32Array> {
    const { radius } = this;
    const count = points.length / 6;
    if (!count) return new Float32Array(0);
    const { device } = this;
    const input = device.createBuffer({ size: points.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const output = device.createBuffer({ size: count * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const read = device.createBuffer({ size: count * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const params = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    try {
      device.queue.writeBuffer(input, 0, points);
      const [bounds, links, triangles, rays, coverage] = this.scene;
      const group = device.createBindGroup({
        layout: this.pipeline.getBindGroupLayout(0),
        entries: [params, bounds, links, triangles, input, rays, output, coverage].map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      // A submission per chunk, each after its parameters, which the queue writes in order.
      for (let first = 0; first < count; first += CHUNK) {
        const chunk = Math.min(CHUNK, count - first);
        const values = new ArrayBuffer(16);
        new Uint32Array(values, 0, 2).set([first, chunk]);
        new Float32Array(values, 8, 1)[0] = radius;
        device.queue.writeBuffer(params, 0, values);
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(Math.ceil(chunk / WORKGROUP));
        pass.end();
        if (first + chunk >= count) encoder.copyBufferToBuffer(output, 0, read, 0, count * 8);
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
