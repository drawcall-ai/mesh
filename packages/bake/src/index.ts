import { channelsOf, type BakeInput, type BakeOutput, type BatchData, type LightData } from "@drawcall/merge";
import { BackSide, DoubleSide } from "three/webgpu";
import type { Baking } from "./options.ts";
import { smoothed } from "./spatial.ts";
import { blurred, mapOf, texelsOf, type Texels } from "./texels.ts";
import { occluders } from "./trace/occluders.ts";
import { AT, TRACED, Tracer } from "./trace/tracer.ts";
import { unwrap } from "./unwrap.ts";
import { vertexValues } from "./vertices.ts";

/** How far off its surface a point traces, in metres, so as not to meet its own surface. */
const OFFSET = 0.0005;
/**
 * Texels across the scene, its bounds' diagonal, that its bake's lengths below take at least: they are in texels of the
 * map's density, or of this finer one for a scene too small for its map to resolve them, such as a tabletop.
 */
const ACROSS = 400;
/** Texels across a lamp that gives no size of its own, which softens its shadows. */
const LAMP = 1;
/**
 * Texels along the occluders at most, each gathering light once, at its centre; a lamp counts from half as far to the
 * occluders gathering its light, as few rays meet a surface right by one, such as its shade.
 */
const GATHERED = 12;
/**
 * Texels across which bounced light, the lamps' and the sky's, which varies slowly, is smoothed in space, across charts,
 * along each surface and across it.
 */
const SMOOTH = [8, 2];
/** Texels within which surfaces around a lamp enclose it, such as a closed socket: a lamp none of whose rays reach farther lights nothing. */
const ENCLOSING = 12;
/**
 * Texels across which direct light, of lamps, what glows and the sky, is blurred, within each chart: the rays of
 * neighbouring texels point different ways, and the blur evens out their noise.
 */
const BLUR = 1;
/**
 * Texels of the map's density that the median triangle of a mesh, a connected part of a batch, spans at most to take
 * its values at its vertices rather than from texels of its own, as finely tessellated scans do: texels inside so small
 * triangles would add little their corners miss, while their charts, padded at every level, would cost several times
 * their texels.
 */
const SMALL = 4;
/** Rays per point, of which few may leave through a room's openings. */
const RAYS = 512;
/** Rays per occluder gathering light, which every ray meeting it averages again. */
const GATHER_RAYS = 128;
/** Bounces of light, of the sky's and of the lamps'. */
const BOUNCES = 3;

/**
 * Bake over the opaque table batches of a merged mesh on `device`, as `baking` says, or nothing, as null, where it
 * asks for no AO and nothing in the source sheds light:
 *
 * - Light, where the source has lights or, where asked, opaque surfaces that glow: the irradiance of its point and
 *   spot lights, direct with soft shadows, and of what glows, as area lights, the rays that meet it, both bounced
 *   BOUNCES times, gathered at every occluder, and a series for the bounces beyond.
 * - AO, where asked: the share of a uniform sky's irradiance that reaches a point, directly or bounced off the
 *   surfaces as the lamps' light is, which three's AO multiplies the scene's environment and ambient light by, so that
 *   it follows whatever sky the scene has; and the mean of the directions that light leaves the scene by, its bent
 *   direction, along which the scene's environment lights the point; its rays aimed through the source's sky portals,
 *   if any, as at a lamp.
 *
 * Each is the sum of direct light, kept sharp, and bounced light, smoothed in space.
 *
 * The meshes of small triangles, such as scans, take their values at their vertices, as `baked`, and the rest are
 * unwrapped into charts of the baked map, every texel bilinear filtering reads traced, then smoothed and filled.
 * Double-sided batches bake each side, which the side drawn takes. Every opaque batch occludes, an alpha-tested one by
 * the share of each triangle `coverage` gives; transparent batches, and batches of materials kept as they are, pass
 * unchanged.
 */
export async function bake({ batches, coverage, albedo, emission, lights, portals }: BakeInput, device: GPUDevice, baking: Baking): Promise<BakeOutput | null> {
  const opaque = batches.filter((batch) => !transparent(batch));
  const opaqueCoverage = batches.flatMap((batch, b) => (transparent(batch) ? [] : [coverage[b]]));
  const { ao, emissive } = baking;
  const glowing = emissive && opaque.some(({ materialId }) => materialId?.some((id) => emission[id].some((v) => v > 0)));
  const lit = lights.length > 0 || glowing;
  if (!lit && !ao) return null;
  const density = baking.density * baking.unit;
  const extent = extentOf(opaque);
  /** A length of `texels` in the scene's units (see ACROSS). */
  const span = (texels: number) => texels / Math.max(density, ACROSS / extent);
  const smoothing = { cell: span(SMOOTH[0]), depth: span(SMOOTH[1]) };
  const glow = glowing ? emission : emission.map((): [number, number, number] => [0, 0, 0]);
  const tracer = new Tracer(device, occluders(opaque, opaqueCoverage, albedo, glow, span(GATHERED)), {
    reach: extent,
    ground: baking.ground,
    enclosing: span(ENCLOSING),
    offset: OFFSET / baking.unit,
    lights,
    portals,
    lamp: span(LAMP),
    rays: RAYS,
  });
  const tabled = opaque.filter((batch) => batch.materialId);
  let baked: Map<BatchData, BatchData>;
  let samples: { texels: Texels; traced: Float32Array } | undefined;
  try {
    await unenclosed(tracer, lights);
    await tracer.gather(BOUNCES, span(GATHERED / 2), GATHER_RAYS);
    // The receivers, the opaque table batches, turned to face the way they show, if back-sided, and per triangle
    // whether it takes values at its vertices.
    const receivers = tabled.map(turnedBack);
    const dense = receivers.map((batch) => denseTriangles(batch, SMALL / density));
    const channels = channelsOf({ light: lit, ao });
    const values = await vertexValues(receivers, dense, receivers.map(twoSided), channels, async (points, surfaces) => {
      const traced = await tracer.trace(points);
      const stored = storedOf({ points, surfaces, traced }, { lit, ao }, smoothing, (values) => values);
      const out = new Float32Array((points.length / 6) * channels);
      stored.forEach((values, k) => values.forEach((v, i) => (out[channels * i + k] = v)));
      return out;
    });
    const valued = receivers.map((batch, b) => ({ ...batch, baked: values[b].front, bakedBack: values[b].back }));
    // AO is mipmapped, as it is seen from afar; light alone is seen up close, without mip levels.
    const unwrapped = await unwrap(valued, dense, receivers.map(twoSided), density, ao);
    if (unwrapped.density < density)
      console.warn(
        `@drawcall/mesh: the baked map holds ${(unwrapped.density / baking.unit).toPrecision(3)} texels per metre rather than the ${baking.density} asked, to fit its largest size; shadows on large surfaces are softer`,
      );
    baked = new Map(tabled.map((batch, b) => [batch, turnedBack(unwrapped.batches[b].batch)]));
    if (unwrapped.width) {
      const texels = texelsOf(unwrapped.batches, unwrapped.width, unwrapped.height);
      samples = { texels, traced: await tracer.trace(texels.points) };
    }
  } finally {
    // Release the scene before allocating the atlas buffers.
    tracer.destroy();
  }
  let map: BakeOutput["map"] = null;
  if (samples) {
    const { texels, traced } = samples;
    const stored = storedOf({ points: texels.points, surfaces: texels.surfaces, traced }, { lit, ao }, smoothing, (values) => blurred(texels, values, BLUR));
    map = { width: texels.width, height: texels.height, texels: mapOf(texels, stored) };
  }
  return { batches: batches.map((batch) => baked.get(batch) ?? batch), light: lit, ao, map };
}

/**
 * The channels stored at each of `points`, on their `surfaces`, from what was `traced` there, unknown inside a solid:
 * the lamps' light, where `lit`, then AO, where `ao`, and its bent direction. Direct light is kept `sharp`, and bounced
 * light, which varies slowly, smoothed in space, `cell` across along each surface and `depth` across it.
 */
function storedOf(
  { points, surfaces, traced }: { points: Float32Array; surfaces: Uint32Array; traced: Float32Array },
  { lit, ao }: { lit: boolean; ao: boolean },
  { cell, depth }: { cell: number; depth: number },
  sharp: (values: Float32Array) => Float32Array,
): Float32Array[] {
  const count = traced.length / TRACED;
  const channel = (k: number) => Float32Array.from({ length: count }, (_, i) => (Number.isNaN(traced[TRACED * i + AT.open]) ? NaN : traced[TRACED * i + k]));
  // Each stored channel's direct offset and its bounced one: the lamps' colour; the sky's irradiance and the sum of the
  // directions it comes from.
  const pairs = [
    ...(lit ? [0, 1, 2].map((k) => [AT.direct + k, AT.bounced + k]) : []),
    ...(ao ? [[AT.sky, AT.reflected], ...[0, 1, 2].map((k) => [AT.leaving + k, AT.reflectedLeaving + k])] : []),
  ];
  const bounced = smoothed(
    points,
    surfaces,
    pairs.map(([, b]) => channel(b)),
    cell,
    depth,
  );
  const summed = pairs.map(([d], j) => sharp(channel(d)).map((v, i) => v + bounced[j][i]));
  if (!ao) return summed;
  const [occlusion, ...leaving] = summed.slice(-4);
  const pointwise = Array.from({ length: 4 }, () => new Float32Array(count));
  for (let i = 0; i < count; i++) [occlusion[i], ...bent([leaving[0][i], leaving[1][i], leaving[2][i]], occlusion[i])].forEach((v, k) => (pointwise[k][i] = v));
  return [...summed.slice(0, -4), ...pointwise];
}

/** The axes a lamp traces the hemispheres around, which together cover every way its light leaves. */
const AXES = [
  [1, 0, 0],
  [-1, 0, 0],
  [0, 1, 0],
  [0, -1, 0],
  [0, 0, 1],
  [0, 0, -1],
];

/**
 * Fails on a lamp that opaque surfaces enclose, such as a bulb's sphere or a closed socket, which would light nothing:
 * one none of whose rays leaves past the enclosing distance, every one meeting the inside of a solid or a surface nearer.
 */
async function unenclosed(tracer: Tracer, lights: LightData[]): Promise<void> {
  const traced = await tracer.trace(Float32Array.from(lights.flatMap(({ position }) => AXES.flatMap((axis) => [...position, ...axis]))));
  // Whether some of lamp l's rays leave, a hemisphere inside a solid, its open share NaN, counting as none.
  const leaves = (l: number) => AXES.some((_, a) => traced[TRACED * (AXES.length * l + a) + AT.open] > 0);
  const enclosed = lights.find((_, l) => !leaves(l));
  if (enclosed)
    throw new Error(
      `@drawcall/mesh: lamp "${enclosed.name}" is enclosed by opaque surfaces, which shadow all its light in the bake; move it out of the mesh around it, such as just under a bulb or inside an open shade, or make that mesh's material transparent or transmissive, as glass is`,
    );
}

/**
 * The bent direction: the mean of the directions the sky's light leaves by, from their sum `leaving` over the light
 * they carry, `carried`, whose length is how alike they are, 0 for none.
 */
function bent(leaving: number[], carried: number): number[] {
  const mean = leaving.map((v) => (carried > 1e-6 ? v / carried : 0));
  const length = Math.hypot(...mean);
  return mean.map((v) => (length > 1 ? v / length : v));
}

/**
 * Per triangle of `batch`, 1 for those of a mesh, a part of it whose triangles share vertices, whose median triangle's
 * longest side is at most `small`, which take their values at their vertices, else 0.
 */
function denseTriangles({ index, position: p }: BatchData, small: number): Uint8Array {
  const root = Uint32Array.from({ length: p.length / 3 }, (_, v) => v);
  const find = (v: number): number => {
    while (root[v] !== v) v = root[v] = root[root[v]];
    return v;
  };
  for (let i = 0; i < index.length; i += 3) for (const q of [1, 2]) root[find(index[i + q])] = find(index[i]);
  const length = (u: number, w: number) => Math.hypot(p[3 * w] - p[3 * u], p[3 * w + 1] - p[3 * u + 1], p[3 * w + 2] - p[3 * u + 2]);
  const meshes = new Map<number, number[]>();
  for (let t = 0; t < index.length; t += 3) {
    const [a, b, c] = [index[t], index[t + 1], index[t + 2]];
    const longest = Math.max(length(a, b), length(b, c), length(c, a));
    meshes.get(find(a))?.push(longest) ?? meshes.set(find(a), [longest]);
  }
  const isDense = new Map([...meshes].map(([mesh, lengths]) => [mesh, lengths.sort((x, y) => x - y)[lengths.length >> 1] <= small]));
  return Uint8Array.from({ length: index.length / 3 }, (_, t) => (isDense.get(find(index[3 * t])) ? 1 : 0));
}

/** How far the opaque `batches` span: the diagonal of their bounds. */
function extentOf(batches: BatchData[]): number {
  const [low, high] = [
    [Infinity, Infinity, Infinity],
    [-Infinity, -Infinity, -Infinity],
  ];
  for (const { position } of batches)
    for (let i = 0; i < position.length; i++) [low[i % 3], high[i % 3]] = [Math.min(low[i % 3], position[i]), Math.max(high[i % 3], position[i])];
  return Math.hypot(high[0] - low[0], high[1] - low[1], high[2] - low[2]);
}

/** The side a table batch draws, or none for a batch of a material kept as it is. */
const sideOf = ({ material }: BatchData) => ("state" in material ? material.state.side : undefined);

const twoSided = (batch: BatchData) => sideOf(batch) === DoubleSide;

/** `batch` turned around if it draws its back faces alone, which it shows: its triangles wound the other way and its normals reversed. */
function turnedBack(batch: BatchData): BatchData {
  if (sideOf(batch) !== BackSide) return batch;
  const index = batch.index.slice();
  for (let t = 0; t < index.length; t += 3) [index[t + 1], index[t + 2]] = [index[t + 2], index[t + 1]];
  return { ...batch, index, normal: batch.normal.map((n) => -n) };
}

function transparent({ material }: BatchData): boolean {
  return "state" in material ? material.state.transparent === true : material.kept.transparent === true;
}
