import type { BakeInput, BakedMap, BatchData } from "@drawcall/merge";
import { BackSide, DoubleSide } from "three/webgpu";
import type { Baking } from "./options.ts";
import { halve, mend } from "./remesh.ts";
import { evenTriangles, type Sides } from "./even.ts";
import { byteOf, sqrtEncoded, srgbDecoded, srgbEncoded } from "./encoding.ts";
import { blurred, levelsOf, texelsOf, type Channel } from "./texels.ts";
import { occluders } from "./trace/occluders.ts";
import { Tracer } from "./trace/tracer.ts";
import { unwrap, type Corners, type UnwrappedBatch } from "./unwrap.ts";
import { vertexValues, weldKey } from "./vertices.ts";

/**
 * Texels of the map's density that a triangle's longest side spans at most to take its AO at its corners rather than
 * from texels of its own, as the triangles of a finely tessellated model do: texels inside so small a triangle would
 * add little its corners miss, while its chart, padded at every level, would cost several times its texels.
 */
const SMALL = 4;
/** How far off its surface, as a share of the radius, a point traces, so as not to meet its own surface. */
const OFFSET = 0.0005;
/** How near a lamp, as a share of the radius, a surface gathering its light counts it: 25 cm in metres. */
const NEAR = 0.25;

/**
 * Bake ambient occlusion over the opaque table batches of a merged mesh on `device`, with options `resolveAO` gave,
 * into an AO map whose texels hold the AO of large triangles, and into each vertex's AO, which holds that of small ones
 * at their corners:
 *
 * 1. Samples over triangles longer than `SMALL` texels are traced: those open throughout, no ray meeting anything,
 *    such as most of a large ground, and those inside a solid throughout take AO 1 at their corners, and those dark
 *    throughout, such as the undersides of tiles, 0. The others are halved, round by round, while longer than
 *    `CHARTED` radii; then T-junctions within a batch are split and sliver triangles left out, so that surfaces unwrap
 *    joined.
 * 2. Triangles no longer than `SMALL` texels are traced at their vertices and take that AO at their corners.
 * 3. The rest are unwrapped into charts, their vertices split on chart seams, and every texel bilinear filtering reads
 *    is traced, then filled and averaged into mip levels. Corner AO next to a chart takes the map's AO there.
 *
 * Double-sided batches bake the AO of each side, which the side drawn takes. Every opaque batch
 * occludes, an alpha-tested one by the share of each triangle `coverage` gives; transparent batches, and batches of
 * materials kept as they are, pass unchanged.
 */
export async function bake(
  { batches, coverage, albedo, lights }: BakeInput,
  device: GPUDevice,
  { radius, density, interior, lamps }: Baking,
): Promise<{ batches: BatchData[]; map: BakedMap }> {
  const opaque = batches.filter((batch) => !transparent(batch));
  const opaqueCoverage = batches.flatMap((batch, b) => (transparent(batch) ? [] : [coverage[b]]));
  const receivers = opaque.filter((batch) => batch.materialId);
  const lit = interior && lamps && lights.length > 0;
  // Back-sided batches turned to face the way they show, and turned back once baked.
  const turned = receivers.map(turnedBack);
  // An interior's rays reach as far as it spans, and count as open once they leave it. Its occluders are cut finer, as
  // each gathers light once, at its centre.
  const reach = interior ? extentOf(opaque) : radius;
  const tracer = new Tracer(device, occluders(opaque, opaqueCoverage, albedo, interior ? radius / 2 : 2 * radius), reach, radius * OFFSET, lit ? lights : []);
  const twoSided = (b: number) => sideOf(turned[b]) === DoubleSide;
  try {
    if (interior) await tracer.gather(true, BOUNCES, radius * NEAR);
    // Inside, AO and light vary over every surface: only triangles inside solids take one value.
    const even = (sides: Sides) => !interior || sides.every(Number.isNaN);
    const divided = await divide(turned, (longest) => longest > SMALL / density, even, twoSided, tracer, radius);
    const mended = divided.map(({ batch }) => mend(batch, radius));
    const pieces = mended.map(({ batch }) => batch);
    const small = pieces.map((batch) => longestSides(batch).map((longest) => (longest <= SMALL / density ? 1 : 0)));
    const atCorners = (b: number, t: number) => small[b][t] === 1;
    const ao = await vertexValues(pieces, atCorners, twoSided, async (points, sides) => ({ values: await tracer.trace(points, (p) => sides[p]), channels: 2 }));
    // A small triangle whose corners differ, as one spanning a crevice, takes texels: blended across it, its corners'
    // AO would shade it as a sawtooth.
    small.forEach((flags, b) => flags.forEach((flag, t) => flag && !agree(ao[b], pieces[b].index, t) && (flags[t] = 0)));
    const light = lit
      ? await vertexValues(
          pieces,
          atCorners,
          () => false,
          async (points) => ({ values: await tracer.light(points), channels: 3 }),
        )
      : [];
    const unwrapped = await unwrap(
      pieces,
      (b, t): Corners | null => {
        const sides = divided[b].even.get(mended[b].origins[t]);
        if (!sides && !small[b][t]) return null;
        const at = (q: number) => pieces[b].index[3 * t + q];
        const corner = (q: number) => [
          ...(sides?.map((v) => (Number.isNaN(v) ? 1 : v)) ?? ao[b].map((values) => values[at(q)])),
          ...(light[b]?.map((values) => values[at(q)]) ?? []),
        ];
        return [corner(0), corner(1), corner(2)];
      },
      twoSided,
      density,
      lit,
    );
    const { width, height, block } = unwrapped;
    if (unwrapped.density < density)
      console.warn(
        `@drawcall/mesh: the baked map holds ${unwrapped.density.toPrecision(3)} texels per unit rather than the ${density} asked, to fit its largest size; contact shadows on large surfaces are softer`,
      );
    const texels = texelsOf(unwrapped.batches, width, height);
    // Each texel's surface traced on its own side, its front's AO.
    const fronts = (traced: Float32Array) => traced.filter((_, i) => i % 2 === 0);
    const blur = Math.max(1, Math.round(BOUNCE_BLUR * radius * unwrapped.density));
    let traced = fronts(await tracer.trace(texels.points));
    if (interior) {
      // The sky's light bounced, which varies slowly, blurred like the lamps', over the light straight through the openings.
      const open = fronts(await tracer.trace(texels.points, () => false, false));
      const bounced = blurred(
        texels,
        traced.map((value, i) => value - open[i]),
        blur,
      );
      traced = open.map((value, i) => value + bounced[i]);
    }
    const occlusion: Channel = { traced, encode: sqrtEncoded, white: 1 };
    let channels = [occlusion];
    let lightScale: number | null = null;
    if (lit) {
      // Bounced light, which varies slowly, blurred over a few centimetres to even out its rays' noise.
      const [direct, bounced] = [await tracer.light(texels.points, "direct"), await tracer.light(texels.points, "bounced")];
      const rgb = [0, 1, 2].map((k) => {
        const spread = blurred(
          texels,
          occlusion.traced.map((_, i) => bounced[3 * i + k]),
          blur,
        );
        return spread.map((value, i) => value + direct[3 * i + k]);
      });
      const scale = brightest([...rgb, ...unwrapped.batches.flatMap(({ light }) => (light ? [light] : []))]);
      lightScale = scale;
      const encode = (value: number) => srgbEncoded(value / scale);
      channels = [...rgb.map((traced) => ({ traced, encode, white: scale })), occlusion];
    }
    const levels = levelsOf(texels, channels, block);
    stitch(unwrapped.batches, levels[0], channels.length, width, height, lightScale);
    const byBatch = new Map(receivers.map((batch, i) => [batch, turnedBack(unwrapped.batches[i].batch)]));
    return { batches: batches.map((batch) => byBatch.get(batch) ?? batch), map: { width, height, channels: lit ? 4 : 1, levels, lightScale } };
  } finally {
    tracer.destroy();
  }
}

/** Bounces of light inside an interior: of the sky's light, through its openings, and of its lamps'. */
const BOUNCES = 2;

/** How far bounced light in the map is blurred across, as a share of the radius: 12 cm in metres. */
const BOUNCE_BLUR = 0.12;

/** How much a small triangle's corners may differ in AO and still take theirs, blended across it. */
const AGREE = 0.1;

/** Whether the corners of triangle `t` of `index` agree in AO on each side, per side `ao` of each vertex. */
function agree(ao: Float32Array[], index: Uint32Array, t: number): boolean {
  return ao.every((values) => {
    const corners = [0, 1, 2].map((q) => values[index[3 * t + q]]);
    return Math.max(...corners) - Math.min(...corners) <= AGREE;
  });
}

/**
 * Of the light this many parts in a thousand, the brightest, are clipped: what a bulb sheds on its own shade would else
 * leave the rest of a room a few levels of a byte.
 */
const CLIPPED = 10;

/** The brightest of `values` but the CLIPPED share, at least a little more than none. */
function brightest(values: ArrayLike<number>[]): number {
  const known = Float32Array.from(values.flatMap((list) => Array.from(list).filter((v) => v > 0))).sort();
  return Math.max(known[Math.floor((known.length - 1) * (1 - CLIPPED / 1000))] ?? 0, 1e-6);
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

/** Triangles at most this many radii long are sampled closely enough to tell whether they are even throughout. */
const SAMPLED = 16;
/** Triangles at most this many radii long are charted rather than halved further where their AO varies. */
const CHARTED = 4;

/**
 * `batches` with their large triangles, those `large` gives, halved round by round until each takes one AO throughout,
 * as `evenTriangles` finds, or is no longer than `CHARTED` radii: a large surface is cut finely only near what darkens
 * it. Each batch comes back with the AO of each triangle even throughout.
 */
async function divide(
  batches: BatchData[],
  large: (longest: number) => boolean,
  keep: (sides: Sides) => boolean,
  twoSided: (batch: number) => boolean,
  tracer: Tracer,
  radius: number,
): Promise<{ batch: BatchData; even: Map<number, Sides> }[]> {
  let divided = batches.map((batch) => ({ batch, even: new Map<number, Sides>(), sampled: new Uint8Array(batch.index.length / 3) }));
  for (;;) {
    const lengths = divided.map(({ batch }) => longestSides(batch));
    const sampling = (b: number, t: number) => !divided[b].sampled[t] && large(lengths[b][t]) && lengths[b][t] <= SAMPLED * radius;
    const found = await evenTriangles(
      divided.map(({ batch }) => batch),
      sampling,
      twoSided,
      tracer,
      radius,
    );
    divided.forEach(({ even, sampled }, b) => {
      for (const [t, value] of found[b]) if (keep(value)) even.set(t, value);
      for (let t = 0; t < sampled.length; t++) if (sampling(b, t)) sampled[t] = 1;
    });
    const split = (b: number, t: number) => large(lengths[b][t]) && lengths[b][t] > CHARTED * radius && !divided[b].even.has(t);
    const splitting = divided.map(({ sampled }, b) => sampled.some((_, t) => split(b, t)));
    if (!splitting.includes(true)) return divided;
    divided = divided.map((piece, b) => {
      if (!splitting[b]) return piece;
      const { batch, even, sampled } = piece;
      const halved = halve(batch, (t) => split(b, t));
      const next = { batch: halved.batch, even: new Map<number, Sides>(), sampled: new Uint8Array(halved.kept.length) };
      halved.kept.forEach((t, i) => {
        if (t < 0) return;
        next.sampled[i] = sampled[t];
        const value = even.get(t);
        if (value !== undefined) next.even.set(i, value);
      });
      return next;
    });
  }
}

/** Per triangle of `batch`, the length of its longest side. */
function longestSides({ position: p, index }: BatchData): Float32Array {
  const longest = new Float32Array(index.length / 3);
  const length = (u: number, w: number) => Math.hypot(p[3 * w] - p[3 * u], p[3 * w + 1] - p[3 * u + 1], p[3 * w + 2] - p[3 * u + 2]);
  for (let t = 0; t < longest.length; t++) {
    const [a, b, c] = [index[3 * t], index[3 * t + 1], index[3 * t + 2]];
    longest[t] = Math.max(length(a, b), length(b, c), length(c, a));
  }
  return longest;
}

/**
 * Each vertex of `batches` that takes its values at its corner but is the same vertex as a charted one given the map's
 * values there on each side, as the GPU filters its finest level `texels` of `channels` interleaved, so that they are
 * continuous across the seam; across a crease, where normals differ, they may step. Then with lamps, each vertex's
 * light written as `lit`, sRGB-encoded over 0 to `lightScale`, a charted vertex's 1.
 */
function stitch(batches: UnwrappedBatch[], texels: Uint8Array, channels: number, width: number, height: number, lightScale: number | null): void {
  const texel = (x: number, y: number, c: number) =>
    texels[channels * (Math.min(height - 1, Math.max(0, y)) * width + Math.min(width - 1, Math.max(0, x))) + c];
  /** Channel `c` at `place`, bilinear between the four texel centres around it, as a byte. */
  const sample = ([u, v]: number[], c: number) => {
    const [x, y] = [u * width - 0.5, v * height - 0.5];
    const [x0, y0] = [Math.floor(x), Math.floor(y)];
    const [fx, fy] = [x - x0, y - y0];
    const top = texel(x0, y0, c) * (1 - fx) + texel(x0 + 1, y0, c) * fx;
    const bottom = texel(x0, y0 + 1, c) * (1 - fx) + texel(x0 + 1, y0 + 1, c) * fx;
    return top * (1 - fy) + bottom * fy;
  };
  for (const side of [0, 1]) {
    const places = new Map<string, number[]>();
    const sided = batches.map(({ batch, charts, backCharts }) => {
      const uvs = side ? batch.bakedBackUv : batch.bakedUv;
      const charted = new Uint8Array(batch.position.length / 3);
      (side ? backCharts : charts)?.forEach((chart, t) => {
        if (chart >= 0) for (let q = 0; q < 3; q++) charted[batch.index[3 * t + q]] = 1;
      });
      if (uvs) charted.forEach((flag, v) => flag && places.set(weldKey(batch, v), [uvs[2 * v] / 65535, uvs[2 * v + 1] / 65535]));
      return charted;
    });
    batches.forEach(({ batch, light }, b) => {
      if (!batch.baked) return;
      const { baked } = batch;
      sided[b].forEach((flag, v) => {
        const place = flag ? undefined : places.get(weldKey(batch, v));
        if (!place) return;
        baked[4 * v + side] = Math.round(sample(place, channels - 1));
        if (light && lightScale && !side) for (let k = 0; k < 3; k++) light[3 * v + k] = srgbDecoded(sample(place, k) / 255) * lightScale;
      });
    });
  }
  if (lightScale)
    for (const unwrapped of batches)
      if (unwrapped.light) {
        const { light } = unwrapped;
        unwrapped.batch = {
          ...unwrapped.batch,
          lit: Uint8Array.from({ length: (light.length / 3) * 4 }, (_, i) =>
            i % 4 === 3 || Number.isNaN(light[(i >> 2) * 3]) ? 255 : byteOf(light[(i >> 2) * 3 + (i % 4)] / lightScale, srgbEncoded),
          ),
        };
      }
}

/** The side a table batch draws, or none for a batch of a material kept as it is. */
const sideOf = ({ material }: BatchData) => ("state" in material ? material.state.side : undefined);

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
