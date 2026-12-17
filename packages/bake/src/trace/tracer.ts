import { bvhOf, DEPTH, type BVH } from "./bvh.ts";
import type { LightData, PortalData } from "@drawcall/merge";
import type { Occluders } from "./occluders.ts";

/**
 * Rays per point a pass traces over the hemisphere, and as many again toward lamps: a point's rays, hundreds, take
 * passes enough that no workgroup runs for long. macOS resets the device once workgroups that run for about a tenth of a
 * second fill the GPU, keeping the display from it, however briefly each dispatch or command buffer runs; workgroups
 * that end soon let it in between them.
 */
const PASS = 32;
/**
 * Points per dispatch: enough workgroups to fill a large GPU, whose passes each run a few hundred milliseconds at most
 * on an Apple M2 Pro, so that a slower GPU's stay well within the seconds Windows lets one run.
 */
const CHUNK = 1 << 16;
/** Points per set of GPU buffers at most, which bounds the memory a trace takes; fewer as each point's sums fill a buffer. */
const CALL = 1 << 20;
/** The share of the rays a point casts meeting a back face first past which it lies inside a solid, hidden. */
const HIDDEN = 0.5;
const WORKGROUP = 64;
/**
 * Floats per triangle of the light gathered, the scene's largest buffer: the BVH's nodes, eight words each and fewer than
 * two per triangle, stay below it.
 */
const STRIDE = 16;
/** Shadow rays per point toward the brightest light reaching it, in the lamp's ball; fainter lights cast fewer. */
const SHADOWS = 16;
/** The share of each point's rays that aim at the sky's portals, where it sees any. */
const AIMED = 0.25;
/** Shadow rays per portal by which a point tells how much of it it sees, toward the centres of its quarters. */
const PROBES = 4;
/**
 * How much a point aims at a portal none of whose probes reach it, as a share of its aim at one it sees whole: rays
 * still aim at every portal in view, so that the probes, missing a window seen through a gap, bias nothing.
 */
const HIDDEN_AIM = 1 / 16;

const SHADER = /* wgsl */ `
struct Params {
  first: u32, count: u32, reach: f32, offset: f32, lights: u32, near: f32, rays: u32, enclosing: f32,
  // The pass's rays over the hemisphere and lights, each from the first to before the second, and whether it is the last.
  hemisphere: vec2u, lamps: vec2u, last: u32,
  // The sky's portals, and how many of each point's rays, its last, aim through them; the endless ground's reflectance,
  // negative without one; and the portals the pass probes, from the first to before the second, which a pass before
  // the rays' does.
  portals: u32, aimed: u32, ground: f32, probed: vec2u,
}

@group(0) @binding(0) var<uniform> params: Params;
// Per node of the BVH eight words, as BVH describes.
@group(0) @binding(1) var<storage, read> nodes: array<u32>;
@group(0) @binding(2) var<storage, read> triangles: array<f32>;
@group(0) @binding(3) var<storage, read> points: array<f32>;
// Per point four vec4s, as AT describes, -1 in place of the open share inside a solid.
@group(0) @binding(4) var<storage, read_write> traced: array<vec4f>;
// Per triangle in leaf order two vec4s: its diffuse colour and its coverage, and the radiance it emits; per light four
// vec4s: position and distance, colour and decay, the way a spot light points and its outer cone's cosine (-2 for a
// point light), its inner cone's and its size; then per sky portal three: its centre and area, and its half sides.
@group(0) @binding(5) var<storage, read> shades: array<vec4f>;
@group(0) @binding(6) var<storage, read> lights: array<vec4f>;
// Per triangle in leaf order and side, front then back, two vec4s: the lamps' irradiance it gathered and its sky's;
// and the directions its sky's light leaves for the sky, each weighted by the light.
@group(0) @binding(7) var<storage, read> gathered: array<vec4f>;
// Per point six vec4s of what its passes have traced so far, each ray by its share: what it met glowing and its open
// rays, the lamps' light bounced and the sky's direct, the directions that left by and the rays that met a back face,
// uncounted, the lamps' direct light and the shares, the sky's light reflected and the directions it left by, and the
// rays cast, uncounted; then per portal, four to a vec4, how much the point aims at it (see aim).
@group(0) @binding(8) var<storage, read_write> sums: array<vec4f>;

// Where point i's sums start.
fn sumsOf(i: u32) -> u32 {
  return i * (6u + (params.portals + 3u) / 4u);
}

// How much point i aims at portal k.
fn aimOf(i: u32, k: u32) -> f32 {
  return sums[sumsOf(i) + 6u + k / 4u][k % 4u];
}

fn vertex(t: u32, c: u32) -> vec3f {
  let i = 9u * t + 3u * c;
  return vec3f(triangles[i], triangles[i + 1u], triangles[i + 2u]);
}

// The distance along the ray to node n's box, or a miss as a distance past tmax.
fn box(n: u32, origin: vec3f, inverse: vec3f, tmax: f32) -> f32 {
  let i = 8u * n;
  let a = (bitcast<vec3f>(vec3u(nodes[i], nodes[i + 1u], nodes[i + 2u])) - origin) * inverse;
  let b = (bitcast<vec3f>(vec3u(nodes[i + 3u], nodes[i + 4u], nodes[i + 5u])) - origin) * inverse;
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
  let share = abs(shades[2u * t].w);
  return share >= 1.0 || f32(hash(vec3u(ray, t)) >> 8u) < share * 16777216.0;
}

// The distance to the nearest triangle along the ray of key ray within tmax that stops it, or tmax + 1 for none,
// whether the ray meets its back, and the triangle.
fn nearest(origin: vec3f, direction: vec3f, tmax: f32, ray: vec2u) -> vec3f {
  let inverse = 1.0 / direction;
  var best = vec3f(tmax + 1.0, 0.0, 0.0);
  // Per level above the node popped, the sibling left to visit, and the two children pushed.
  var stack: array<u32, ${DEPTH + 1}>;
  var top = 1u;
  stack[0] = 0u;
  while (top > 0u) {
    top -= 1u;
    let n = stack[top];
    if (box(n, origin, inverse, min(best.x, tmax)) > min(best.x, tmax)) { continue; }
    let link = nodes[8u * n + 6u];
    let info = nodes[8u * n + 7u];
    if ((info >> 16u) == 0xffffu) {
      for (var t = link; t < link + (info & 0xffffu); t++) {
        let hit = triangle(t, origin, direction, tmax);
        if (hit.x > best.x) { continue; }
        // The back of a double-sided triangle is in view, not the inside of a solid.
        let back = select(0.0, hit.y, shades[2u * t].w > 0.0);
        // Of triangles met at exactly the same distance, such as an axis-aligned face and its reverse, the one in view
        // where both are reached; where rounding parts them, the nearer.
        if ((hit.x < best.x || back < best.y) && stops(t, ray)) { best = vec3f(hit.x, back, bitcast<f32>(t)); }
      }
    } else {
      // The nearer child along the split axis on top, so that its hits cull the farther one's.
      let leftFirst = direction[info] >= 0.0;
      stack[top] = select(n + 1u, n + link, leftFirst);
      stack[top + 1u] = select(n + link, n + 1u, leftFirst);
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

// The irradiance of light l at point p of normal n, as three lights a surface, were nothing between, the light counted
// no nearer than near.
fn reaching(l: u32, p: vec3f, n: vec3f, near: f32) -> vec3f {
  let at = lights[4u * l];
  let color = lights[4u * l + 1u];
  let spot = lights[4u * l + 2u];
  let to = at.xyz - p;
  let d = length(to);
  var falloff = max(dot(n, to / d), 0.0) / max(pow(max(d, near), color.w), 0.01);
  if (at.w > 0.0) { falloff *= pow(saturate(1.0 - pow(d / at.w, 4.0)), 2.0); }
  if (spot.w > -1.5) { falloff *= smoothstep(spot.w, lights[4u * l + 3u].x, dot(-to / d, spot.xyz)); }
  return color.rgb * falloff;
}

// The irradiance of the pass's lights at point p of normal n where nothing comes between, none counted nearer than
// near, added to sum.
fn direct(p: vec3f, n: vec3f, ray: vec2u, near: f32, sum: vec3f) -> vec3f {
  // Each light casts shadow rays by how much of the brightest's light it gives, as the square root, of SHADOWS for
  // the brightest down to one: so few rays leave a faint light's shadows noisy by a share of the point's light too
  // small to see, and every light still casts its shadows, at no distance cut off.
  var brightest = 0.0;
  for (var l = 0u; l < params.lights; l++) {
    let light = reaching(l, p, n, near);
    brightest = max(brightest, max(light.r, max(light.g, light.b)));
  }
  var irradiance = sum;
  for (var l = params.lamps.x; l < params.lamps.y; l++) {
    let light = reaching(l, p, n, near);
    let strength = max(light.r, max(light.g, light.b));
    if (strength <= 0.0) { continue; }
    let rays = u32(clamp(ceil(${SHADOWS}.0 * sqrt(strength / brightest)), 1.0, ${SHADOWS}.0));
    // A lamp is a ball of its size across, not a point: its shadows soften, sampled at points spread evenly through it.
    let at = lights[4u * l].xyz;
    var seen = 0.0;
    for (var s = 0u; s < rays; s++) {
      let bits = vec3f(vec3u(hash(vec3u(ray, s)), hash(vec3u(ray.yx, s + 7u)), hash(vec3u(ray + 3u, s))) >> vec3u(8u)) / 16777216.0;
      let z = bits.x * 2.0 - 1.0;
      let angle = bits.y * 6.283185307;
      let offset = vec3f(sqrt(1.0 - z * z) * vec2f(cos(angle), sin(angle)), z) * pow(bits.z, 1.0 / 3.0) * 0.5 * lights[4u * l + 3u].y;
      let toward = at + offset - p;
      let far = length(toward);
      seen += select(1.0, 0.0, nearest(p, toward / far, far * 0.999, vec2u(ray.x, ray.y * ${SHADOWS}u + s)).x <= far * 0.999);
    }
    irradiance += light * seen / f32(rays);
  }
  return irradiance;
}

// Ray r of the cosine-weighted rays, the first of params.rays, over the hemisphere around +z: stratified in radius, by
// a radical inverse in angle.
fn ray(r: u32) -> vec3f {
  let u = (f32(r) + 0.5) / f32(params.rays - params.aimed);
  let angle = f32(reverseBits(r)) * (6.283185307 / 4294967296.0);
  return vec3f(sqrt(u) * cos(angle), sqrt(u) * sin(angle), sqrt(1.0 - u));
}

// Sky portal k: its centre and area, and its half sides, which are square to each other.
fn portal(k: u32) -> array<vec4f, 3> {
  let at = 4u * params.lights + 3u * k;
  return array<vec4f, 3>(lights[at], lights[at + 1u], lights[at + 2u]);
}

// How much a point at p of normal n aims at portal k: its solid angle, as its centre sees it, by the cosine there; by
// the share of its quarters' centres the point sees, at least HIDDEN_AIM, so that it aims at the windows of its own room
// rather than at those behind its walls.
fn aim(k: u32, p: vec3f, n: vec3f, key: u32) -> f32 {
  let q = portal(k);
  let to = q[0].xyz - p;
  let d2 = max(dot(to, to), 1e-8);
  let toward = to * inverseSqrt(d2);
  let solid = q[0].w * abs(dot(toward, normalize(cross(q[1].xyz, q[2].xyz)))) * max(dot(n, toward), 0.0) / d2;
  if (solid <= 0.0) { return 0.0; }
  var seen = 0.0;
  for (var j = 0u; j < ${PROBES}u; j++) {
    let corner = vec2f(f32(j & 1u), f32(j >> 1u)) - 0.5;
    let at = q[0].xyz + corner.x * q[1].xyz + corner.y * q[2].xyz - p;
    let far = length(at);
    if (dot(at, n) <= 0.0) { continue; }
    seen += select(0.0, 1.0, nearest(p, at / far, far * 0.999, vec2u(key, ${PROBES}u * k + j)).x > far * 0.999);
  }
  return solid * mix(${HIDDEN_AIM}, 1.0, seen / ${PROBES}.0);
}

// The density over directions from origin of the rays point i aims through the portals, of each by its aim out of
// total: of the portals the line along direction crosses, the area each sees, by its distance.
fn aimedDensity(origin: vec3f, direction: vec3f, i: u32, total: f32) -> f32 {
  var density = 0.0;
  for (var k = 0u; k < params.portals; k++) {
    let q = portal(k);
    let face = cross(q[1].xyz, q[2].xyz);
    let facing = dot(direction, face);
    if (abs(facing) < 1e-12) { continue; }
    let t = dot(q[0].xyz - origin, face) / facing;
    let h = origin + t * direction - q[0].xyz;
    if (t <= 0.0 || abs(dot(h, q[1].xyz)) > dot(q[1].xyz, q[1].xyz) || abs(dot(h, q[2].xyz)) > dot(q[2].xyz, q[2].xyz)) { continue; }
    density += aimOf(i, k) / total * t * t * length(face) / (q[0].w * abs(facing));
  }
  return density;
}

// The direction from origin to a point of a portal, picked by point i's aim out of total, at random by the hash bits.
fn aimed(origin: vec3f, i: u32, total: f32, bits: vec3f) -> vec3f {
  var left = bits.x * total;
  var k = 0u;
  for (; k + 1u < params.portals; k++) {
    left -= aimOf(i, k);
    if (left < 0.0) { break; }
  }
  let q = portal(k);
  return normalize(q[0].xyz + (2.0 * bits.y - 1.0) * q[1].xyz + (2.0 * bits.z - 1.0) * q[2].xyz - origin);
}

// What the ray along direction from origin meets within its reach: nothing (0), a surface (1), with what it emits, the
// irradiance of a cosine-weighted ray's share of a uniform radiance being pi times that radiance, the diffuse share of
// the lamps' light it gathered on the side met, and the diffuse share of the sky's light and of the directions that
// light left by, or the inside of a solid (2); and how far.
struct Met { kind: u32, glow: vec3f, light: vec3f, sky: f32, leaving: vec3f, distance: f32 }

fn met(origin: vec3f, direction: vec3f, key: vec2u) -> Met {
  let hit = nearest(origin, direction, params.reach, key);
  if (hit.x > params.reach) { return Met(0u, vec3f(0.0), vec3f(0.0), 0.0, vec3f(0.0), hit.x); }
  if (hit.y > 0.0) { return Met(2u, vec3f(0.0), vec3f(0.0), 0.0, vec3f(0.0), hit.x); }
  let t = bitcast<u32>(hit.z);
  let face = cross(vertex(t, 1u) - vertex(t, 0u), vertex(t, 2u) - vertex(t, 0u));
  let side = 4u * t + select(0u, 2u, dot(face, direction) > 0.0);
  let shade = shades[2u * t].rgb;
  let grey = (shade.r + shade.g + shade.b) / 3.0;
  return Met(1u, shades[2u * t + 1u].rgb * 3.141592654, gathered[side].rgb * shade, gathered[side].w * grey, gathered[side + 1u].xyz * grey, hit.x);
}

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= params.count) { return; }
  let i = params.first + id.x;
  let normal = vec3f(points[6u * i + 3u], points[6u * i + 4u], points[6u * i + 5u]);
  // A point without a normal, such as a degenerate triangle's, which no ray meets, traces nothing: its rays' directions
  // would be NaN, which some GPUs let into every box of the BVH.
  if (dot(normal, normal) < 0.25) {
    traced[4u * i] = vec4f(0.0, 0.0, 0.0, -1.0);
    traced[4u * i + 1u] = vec4f(0.0);
    traced[4u * i + 2u] = vec4f(0.0);
    traced[4u * i + 3u] = vec4f(0.0);
    return;
  }
  let origin = vec3f(points[6u * i], points[6u * i + 1u], points[6u * i + 2u]) + params.offset * normal;
  let helper = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(normal.x) < 0.9);
  // The directions turned about the normal by an angle of the point's position, so that neighbouring points cast
  // different rays: with the same rays everywhere, the AO of a flat surface steps along the outline of what each ray
  // meets. The same point, on charts that share it, turns them alike.
  let angle = f32(hash(vec3u(vec3i(floor(origin * 1024.0)))) >> 8u) * (6.283185307 / 16777216.0);
  let x = normalize(cross(helper, normal));
  let y = cross(normal, x);
  let tangent = cos(angle) * x + sin(angle) * y;
  let frame = mat3x3f(tangent, cross(normal, tangent), normal);
  if (params.probed.y > params.probed.x) {
    for (var k = params.probed.x; k < params.probed.y; k++) { sums[sumsOf(i) + 6u + k / 4u][k % 4u] = aim(k, origin, normal, i); }
    return;
  }
  // The sky's radiance is 1 / pi all round, so that each ray leaving brings its share of the sky's irradiance, directly,
  // and each meeting a surface its share of what that surface reflects of the sky's light it gathered; and the
  // directions each light finally leaves by, the ray's own or those the surface's light left by. Carried from the pass
  // before, so that every sum adds its rays in the order one pass would.
  var glow = sums[sumsOf(i)].xyz;
  var open = sums[sumsOf(i)].w;
  var bounced = sums[sumsOf(i) + 1u].xyz;
  var sky = sums[sumsOf(i) + 1u].w;
  var leaving = sums[sumsOf(i) + 2u].xyz;
  var back = sums[sumsOf(i) + 2u].w;
  var casts = sums[sumsOf(i) + 5u].x;
  var shares = sums[sumsOf(i) + 3u].w;
  var reflected = sums[sumsOf(i) + 4u].w;
  var reflectedLeaving = sums[sumsOf(i) + 4u].xyz;
  // The sky through the portals is light as a lamp's is: the last params.aimed rays aim at it, each portal by how much
  // of it the point sees, so that the few rays that would find a room's windows at random leave no noise. Every ray
  // counts by its cosine over the density of both ways it could have been cast, cosine-weighted or aimed, as multiple
  // importance sampling's balance heuristic has it: no ray outweighs a cosine-weighted one, however little the point
  // aims at the portal it crosses, such as one its probes missed. Each ray's share, w, sums to 1 over the hemisphere.
  var total = 0.0;
  for (var k = 0u; k < params.portals; k++) { total += aimOf(i, k); }
  let aiming = select(0.0, f32(params.aimed), total > 0.0);
  let cosine = f32(params.rays - params.aimed);
  // The aimed rays' portals and places on them spread evenly, along the R3 sequence, shifted at random per point.
  let shift = vec3f(vec3u(hash(vec3u(i, 0u, 5u)), hash(vec3u(i, 0u, 6u)), hash(vec3u(i, 0u, 7u))) >> vec3u(8u)) / 16777216.0;
  for (var r = params.hemisphere.x; r < params.hemisphere.y; r++) {
    let toPortal = r >= params.rays - params.aimed;
    if (toPortal && aiming == 0.0) { continue; }
    let bits = fract(shift + f32(r - (params.rays - params.aimed)) * vec3f(0.8191725134, 0.6710436067, 0.5497004779));
    let direction = select(normalize(frame * ray(r)), aimed(origin, i, total, bits), toPortal);
    let facing = dot(direction, normal);
    let density = select(0.0, aimedDensity(origin, direction, i, total), aiming > 0.0);
    // An aimed ray that rounding puts just past its portal's edge counts as none.
    if (facing <= 0.0 || (toPortal && density <= 0.0)) { continue; }
    let w = facing / (cosine * facing + 3.141592654 * aiming * density);
    let m = met(origin, direction, vec2u(i, r));
    casts += 1.0;
    back += select(0.0, 1.0, m.kind == 2u);
    if (m.kind == 2u) { continue; }
    // A ray leaving below the horizon meets the endless ground, where there is one, which reflects the whole open sky's
    // light, its directions the cosine-weighted mean over open ground, straight up at 2/3.
    let grounded = m.kind == 0u && params.ground >= 0.0 && direction.y < 0.0;
    let leaves = m.kind == 0u && !grounded;
    glow += w * m.glow;
    open += select(0.0, w, m.distance > params.enclosing);
    bounced += w * m.light;
    sky += select(0.0, w, leaves);
    leaving += select(vec3f(0.0), w * direction, leaves);
    reflected += w * select(m.sky, params.ground, grounded);
    reflectedLeaving += w * select(m.leaving, vec3f(0.0, params.ground * 2.0 / 3.0, 0.0), grounded);
    shares += w;
  }
  let lit = direct(origin, normal, vec2u(i, 0u), params.near, sums[sumsOf(i) + 3u].xyz);
  sums[sumsOf(i)] = vec4f(glow, open);
  sums[sumsOf(i) + 1u] = vec4f(bounced, sky);
  sums[sumsOf(i) + 2u] = vec4f(leaving, back);
  sums[sumsOf(i) + 3u] = vec4f(lit, shares);
  sums[sumsOf(i) + 4u] = vec4f(reflectedLeaving, reflected);
  sums[sumsOf(i) + 5u] = vec4f(casts, 0.0, 0.0, 0.0);
  if (params.last == 0u) { return; }
  // Averaged over the rays that met no back face, by their shares.
  let weight = max(shares, 1e-12);
  traced[4u * i] = vec4f(lit + glow / weight, select(open / weight, -1.0, back >= ${HIDDEN} * max(casts, 1.0)));
  traced[4u * i + 1u] = vec4f(bounced / weight, sky / weight);
  traced[4u * i + 2u] = vec4f(leaving / weight, reflected / weight);
  traced[4u * i + 3u] = vec4f(reflectedLeaving / weight, 0.0);
}
`;

/**
 * Per point of a trace, what reaches it, at these offsets of its TRACED values: the direct irradiance of the lamps and
 * of what the occluders emit, red, green and blue, in three's units of a light's colour times its intensity; the share
 * of its rays that meet nothing nearer than the enclosing distance, NaN for a side inside a solid, as most of its rays
 * meet back faces first; the irradiance of that light bounced off the occluders' diffuse colours, as many times as
 * `gather` gathered it; the irradiance of a uniform sky of irradiance 1 directly, and the sum of the directions it
 * comes from, x, y and z, each weighted by its share of it; and the same of the sky's light bounced off what the rays
 * meet, or the ground below the horizon (see `Tracing.ground`), the directions being those it left the scene by.
 * Direct light varies sharply and bounced light slowly, as the lamps' does.
 */
export const AT = { direct: 0, open: 3, bounced: 4, sky: 7, leaving: 8, reflected: 11, reflectedLeaving: 12 } as const;
/** Values per point of a trace (see AT). */
export const TRACED = 16;

/** How a `Tracer` traces, its distances in the scene's units. */
export interface Tracing {
  /** How far rays reach, as far as the occluders span, past which they leave for the sky, or the ground (see `ground`). */
  reach: number;
  /** The reflectance of an endless ground that rays leaving below the horizon meet, or null for the sky all round. */
  ground: number | null;
  /** How near surfaces around a lamp enclose it, which `open` counts its rays past (see AT). */
  enclosing: number;
  /** How far off its surface a point traces, so as not to meet its own surface. */
  offset: number;
  lights: LightData[];
  /** The sky's portals, which a share of each point's rays aim at, as at a lamp (see `AIMED`). */
  portals: PortalData[];
  /** How far across a lamp is that has no size of its own, which softens its shadows. */
  lamp: number;
  /** Rays per point, by default. */
  rays: number;
}

/**
 * Traces among occluding triangles on a WebGPU device, from points over the hemisphere around each one's normal,
 * everything that reaches them at once (see AT). Until `destroy`.
 */
export class Tracer {
  private readonly pipeline: GPUComputePipeline;
  private readonly bvh: BVH;
  /** The BVH's nodes and triangles, the triangles' colours, coverage and emission, the lights, and the light gathered. */
  private readonly scene: GPUBuffer[];
  /** The occluders' mean diffuse colour by area, red, green and blue, and grey, at most 0.9. */
  private readonly reflectance: number[];
  /** Per triangle in leaf order whether it is double-sided, its back a surface in view rather than a solid's inside. */
  private readonly twoSided: Uint8Array;

  constructor(
    private readonly device: GPUDevice,
    { triangles, coverage, albedo, emission }: Occluders,
    private readonly tracing: Tracing,
  ) {
    const { lights, portals, lamp } = tracing;
    const { maxBufferSize, maxStorageBufferBindingSize } = device.limits;
    const [count, most] = [triangles.length / 9, Math.floor(Math.min(maxBufferSize, maxStorageBufferBindingSize) / (4 * STRIDE))];
    if (count > most)
      throw new Error(
        `@drawcall/mesh: the bake traces ${count} triangles, counted after splitting long ones, but this GPU's buffers hold at most ${most}; lower the bake's density or split the scene into several loads`,
      );
    const bvh = (this.bvh = bvhOf(triangles));
    const shades = new Float32Array(bvh.order.length * 8);
    bvh.order.forEach((t, i) => shades.set([...albedo.subarray(3 * t, 3 * t + 3), coverage[t], ...emission.subarray(3 * t, 3 * t + 3), 0], 8 * i));
    this.reflectance = meanAlbedo(triangles, albedo);
    this.twoSided = Uint8Array.from(bvh.order, (t) => (coverage[t] < 0 ? 1 : 0));
    const lit = lights.flatMap(({ position, color, distance, decay, direction, cone, size }) => [
      ...[...position, distance, ...color, decay],
      ...[...direction, cone[0], cone[1], size ?? lamp, 0, 0],
    ]);
    const portalled = portals.flatMap(({ center, u, v }) => {
      const face = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
      return [...center, 4 * Math.hypot(...face), ...u, 0, ...v, 0];
    });
    const buffers = [bvh.nodes, bvh.triangles, shades, Float32Array.from([...lit, ...portalled]), new Float32Array(bvh.order.length * STRIDE)];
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
   * Gather light at each side of every occluder that rays meet, its front and a double-sided one's back, at its
   * centre, by `rays` rays, `bounces` times over, each time adding what rays bring back off the others, which every
   * later trace then adds: the sky's, and the lights', lamps nearer than `near` counted from `near`, as few rays meet a
   * surface right by a lamp, such as its shade, and each would bring back enough to stand out; and the directions the
   * sky's light leaves by. The last round also adds the bounces beyond it, as a geometric series of its own bounce at
   * the occluders' mean reflectance, by area, which white rooms are otherwise short of.
   */
  async gather(bounces: number, near: number, rays: number): Promise<void> {
    const { triangles } = this.bvh;
    const count = triangles.length / 9;
    const gathered = new Float32Array(count * STRIDE);
    // The sides gathering, each a triangle in leaf order times 2 plus its side, and their points.
    const sides: number[] = [];
    const points: number[] = [];
    for (let t = 0; t < count; t++) {
      const v = (c: number, k: number) => triangles[9 * t + 3 * c + k];
      const [ux, uy, uz, wx, wy, wz] = [0, 1, 2, 0, 1, 2].map((k, i) => v(i < 3 ? 1 : 2, k) - v(0, k));
      const n = [uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx];
      const length = Math.hypot(...n) || 1;
      const centre = [0, 1, 2].map((k) => (v(0, k) + v(1, k) + v(2, k)) / 3);
      for (const side of this.twoSided[t] ? [0, 1] : [0]) {
        sides.push(2 * t + side);
        points.push(...centre, ...n.map((c) => ((side ? -1 : 1) * c) / length));
      }
    }
    const at = Float32Array.from(points);
    // The rest of the series per value: the lamps' light by each channel's reflectance, the sky's and its directions by grey.
    const rest = [0, 1, 2, 3, 3, 3, 3].map((k) => this.reflectance[k] / (1 - this.reflectance[k]));
    for (let round = 0; round < bounces; round++) {
      const traced = await this.trace(at, near, rays);
      const last = round === bounces - 1 && round > 0;
      sides.forEach((i, p) => {
        const t = TRACED * p;
        // A side inside a solid gathers nothing.
        if (Number.isNaN(traced[t + AT.open])) return;
        // The lamps' light, the sky's, and the directions it leaves by.
        const values = [
          ...[0, 1, 2].map((k) => traced[t + AT.direct + k] + traced[t + AT.bounced + k]),
          traced[t + AT.sky] + traced[t + AT.reflected],
          ...[0, 1, 2].map((k) => traced[t + AT.leaving + k] + traced[t + AT.reflectedLeaving + k]),
        ];
        values.forEach((value, k) => (gathered[8 * i + k] = value + (last ? (value - gathered[8 * i + k]) * rest[k] : 0)));
      });
      this.device.queue.writeBuffer(this.scene[4], 0, gathered);
    }
  }

  /**
   * Per point of `points`, a point of a surface and its unit normal (x, y, z, nx, ny, nz each), traced off the surface
   * along it, what reaches it (see AT), by `rays` rays each, lamps nearer than `near` counted from `near`.
   */
  async trace(points: Float32Array, near = 0, rays = this.tracing.rays): Promise<Float32Array> {
    const count = points.length / 6;
    const out = new Float32Array(count * TRACED);
    const call = Math.min(CALL, Math.floor(this.device.limits.maxStorageBufferBindingSize / this.sumsBytes));
    for (let first = 0; first < count; first += call)
      out.set(await this.traceCall(points.slice(first * 6, Math.min(count, first + call) * 6), near, rays), first * TRACED);
    for (let i = AT.open; i < out.length; i += TRACED) if (out[i] < 0) out[i] = NaN;
    return out;
  }

  /** Bytes per point of the sums its passes carry (see the shader's sums). */
  private get sumsBytes(): number {
    return (6 + Math.ceil(this.tracing.portals.length / 4)) * 16;
  }

  /** What reaches each point of `points`, in one set of GPU buffers. */
  private async traceCall(points: Float32Array<ArrayBuffer>, near: number, rays: number): Promise<Float32Array> {
    const count = points.length / 6;
    if (!count) return new Float32Array(0);
    const { device } = this;
    const bytes = count * TRACED * 4;
    const input = device.createBuffer({ size: points.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const output = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const read = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const params = device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    // Zeros, as WebGPU creates buffers, for the first pass to start from.
    const portals = this.tracing.portals.length;
    const sums = device.createBuffer({ size: count * this.sumsBytes, usage: GPUBufferUsage.STORAGE });
    try {
      device.queue.writeBuffer(input, 0, points);
      const [nodes, triangles, shades, lights, gathered] = this.scene;
      const group = device.createBindGroup({
        layout: this.pipeline.getBindGroupLayout(0),
        entries: [params, nodes, triangles, input, output, shades, lights, gathered, sums].map((buffer, binding) => ({
          binding,
          resource: { buffer },
        })),
      });
      const lamps = this.tracing.lights.length;
      const passes = Math.max(1, Math.ceil(rays / PASS), Math.ceil((lamps * SHADOWS) / PASS));
      // Passes probing the portals first, as many shadow rays each as a pass of rays traces.
      const probing = Math.ceil((portals * PROBES) / PASS);
      // A submission per pass of each chunk, each after its parameters, which the queue writes in order.
      for (let first = 0; first < count; first += CHUNK) {
        const chunk = Math.min(CHUNK, count - first);
        const values = new ArrayBuffer(80);
        new Uint32Array(values, 0, 2).set([first, chunk]);
        new Float32Array(values, 8, 2).set([this.tracing.reach, this.tracing.offset]);
        new Uint32Array(values, 16, 1).set([lamps]);
        new Float32Array(values, 20, 1).set([near]);
        new Uint32Array(values, 24, 1).set([rays]);
        new Float32Array(values, 28, 1).set([this.tracing.enclosing]);
        new Uint32Array(values, 52, 2).set([portals, portals ? Math.floor(rays * AIMED) : 0]);
        new Float32Array(values, 60, 1).set([this.tracing.ground ?? -1]);
        for (let p = -probing; p < passes; p++) {
          const span = (total: number, each: number, at = p) => [Math.min(total, Math.max(at, 0) * each), Math.min(total, Math.max(at + 1, 0) * each)];
          new Uint32Array(values, 32, 5).set([...span(rays, PASS), ...span(lamps, PASS / SHADOWS), p === passes - 1 ? 1 : 0]);
          new Uint32Array(values, 64, 2).set(p < 0 ? span(portals, PASS / PROBES, p + probing) : [0, 0]);
          device.queue.writeBuffer(params, 0, values);
          const encoder = device.createCommandEncoder();
          const pass = encoder.beginComputePass();
          pass.setPipeline(this.pipeline);
          pass.setBindGroup(0, group);
          pass.dispatchWorkgroups(Math.ceil(chunk / WORKGROUP));
          pass.end();
          device.queue.submit([encoder.finish()]);
        }
      }
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(output, 0, read, 0, bytes);
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      return new Float32Array(read.getMappedRange().slice(0));
    } finally {
      for (const buffer of [input, output, read, params, sums]) buffer.destroy();
    }
  }

  destroy(): void {
    for (const buffer of this.scene) buffer.destroy();
  }
}

/** The mean of `albedo`, a colour per triangle of `triangles`, by area: red, green and blue, and grey, each at most 0.9. */
function meanAlbedo(triangles: Float32Array, albedo: Float32Array): number[] {
  const sums = [0, 0, 0];
  let total = 0;
  for (let t = 0; t < triangles.length / 9; t++) {
    const v = (c: number, k: number) => triangles[9 * t + 3 * c + k];
    const [ux, uy, uz, wx, wy, wz] = [0, 1, 2, 0, 1, 2].map((k, i) => v(i < 3 ? 1 : 2, k) - v(0, k));
    const area = Math.hypot(uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx);
    for (let k = 0; k < 3; k++) sums[k] += area * albedo[3 * t + k];
    total += area;
  }
  const mean = sums.map((sum) => (total > 0 ? sum / total : 0));
  return [...mean, (mean[0] + mean[1] + mean[2]) / 3].map((v) => Math.min(0.9, v));
}
