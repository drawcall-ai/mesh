import type { BakeInput, BakedMap, BatchData } from "@drawcall/merge";
import { BackSide, DoubleSide } from "three/webgpu";
import type { Baking } from "./options.ts";
import { halve, mend } from "./remesh.ts";
import { evenTriangles, type Sides } from "./even.ts";
import { byteOf, sqrtEncoded, srgbEncoded } from "./encoding.ts";
import { blurred, levelsOf, texelsOf, type Channel } from "./texels.ts";
import { occluders } from "./trace/occluders.ts";
import { Tracer } from "./trace/tracer.ts";
import { unwrap, type Corners, type UnwrappedBatch } from "./unwrap.ts";
import { vertexValues } from "./vertices.ts";

// Distances in metres, which a bake turns into scene units by its unit.
/** How far off its surface a point traces, so as not to meet its own surface. */
const OFFSET = 0.0005;
/** How near a lamp a surface gathering its light counts it: few rays meet a surface right by one, such as its shade. */
const NEAR = 0.25;
/** How far across a lamp is, which softens its shadows. */
const LAMP = 0.05;
/** How long an inside's occluders are at most, each gathering light once, at its centre. */
const GATHERED = 0.5;
/** How far bounced light in the baked map is blurred across, which varies slowly and its rays leave noisy. */
const BOUNCE_BLUR = 0.12;
/** How far the sky's light straight through the openings is blurred across inside, where a texel's few rays that leave leave it noisy. */
const OPEN_BLUR = 0.04;
/** The length an inside's triangles are halved and mended by, as the radius is outside. */
const INSIDE = 1;

/**
 * Texels of the map's density that the median triangle of a mesh, a connected part of a batch, spans at most to take
 * its values at its vertices rather than from texels of its own, as finely tessellated scans do: texels inside so small
 * triangles would add little their corners miss, while their charts, padded at every level, would cost several times
 * their texels.
 */
const SMALL = 4;
/** Rays per point inside, where few leave through the openings. */
const INSIDE_RAYS = 256;
/** Bounces of light inside: of the sky's light, through the openings, and of the lamps', beyond which a series adds the rest. */
const BOUNCES = 2;

/**
 * Bake over the opaque table batches of a merged mesh on `device`, as `baking` says, into a baked map, whose texels hold
 * the values of the triangles of meshes with large triangles, and into each vertex of meshes of small ones:
 *
 * - Outside, AO: the share of the cosine-weighted hemisphere no occluder blocks within the radius. Triangles open,
 *   inside a solid or dark throughout, such as most of a large ground, take one value at their corners, and the
 *   others are halved, round by round, while longer than `CHARTED` radii.
 * - Inside, sky light: the share of a unit sky's light reaching a point through the openings, directly or off the
 *   surfaces, gathered at every occluder twice over. With lamps, lamplight likewise: their irradiance, direct with soft
 *   shadows and bounced. Bounced light is blurred within each chart.
 *
 * T-junctions within a batch are split and sliver triangles left out, so that surfaces unwrap joined; meshes of large
 * triangles are unwrapped into charts and every texel bilinear filtering reads is traced, then filled and averaged
 * into mip levels. Double-sided batches bake each side, which the side drawn takes. Every opaque batch occludes, an
 * alpha-tested one by the share of each triangle `coverage` gives; transparent batches, and batches of materials kept
 * as they are, pass unchanged.
 */
export async function bake(
  { batches, coverage, albedo, lights }: BakeInput,
  device: GPUDevice,
  baking: Baking,
): Promise<{ batches: BatchData[]; map: BakedMap }> {
  const metres = (length: number) => length / baking.unit;
  const density = baking.density * baking.unit;
  const inside = "inside" in baking;
  const lamps = "inside" in baking && baking.inside.lamps && lights.length > 0;
  const radius = "outside" in baking ? metres(baking.outside.radius) : metres(INSIDE);
  const opaque = batches.filter((batch) => !transparent(batch));
  const opaqueCoverage = batches.flatMap((batch, b) => (transparent(batch) ? [] : [coverage[b]]));
  const receivers = opaque.filter((batch) => batch.materialId);
  // Back-sided batches turned to face the way they show, and turned back once baked.
  const turned = receivers.map(turnedBack);
  // Inside, rays reach as far as it spans, and count as open once they leave it.
  const reach = inside ? extentOf(opaque) : radius;
  const split = inside ? metres(GATHERED) : 2 * radius;
  const tracer = new Tracer(
    device,
    occluders(opaque, opaqueCoverage, albedo, split),
    reach,
    metres(OFFSET),
    lamps ? lights : [],
    metres(LAMP),
    inside ? INSIDE_RAYS : undefined,
  );
  const twoSided = (b: number) => sideOf(turned[b]) === DoubleSide;
  try {
    if (inside) await tracer.gather(true, BOUNCES, metres(NEAR));
    const divided = inside
      ? turned.map((batch) => ({ batch, even: new Map<number, Sides>() }))
      : await divide(turned, SMALL / density, twoSided, tracer, radius);
    const mended = divided.map(({ batch }) => mend(batch, radius));
    const pieces = mended.map(({ batch }) => batch);
    const dense = pieces.map((batch) => denseTriangles(batch, SMALL / density));
    const atVertices = (b: number, t: number) => dense[b][t] === 1;
    const traceAt = async (points: number[], sides: boolean[]) => ({ values: await tracer.trace(points, (p) => sides[p]), channels: 2 });
    const values = await vertexValues(pieces, atVertices, twoSided, traceAt);
    const lamplight = lamps
      ? await vertexValues(
          pieces,
          atVertices,
          () => false,
          async (points) => ({ values: await tracer.light(points), channels: 3 }),
        )
      : [];
    const unwrapped = await unwrap(
      pieces,
      (b, t): Corners | null => {
        const sides = divided[b].even.get(mended[b].origins[t]);
        if (!sides && !dense[b][t]) return null;
        const at = (q: number) => pieces[b].index[3 * t + q];
        const corner = (q: number) => [
          ...(sides?.map((v) => (Number.isNaN(v) ? 1 : v)) ?? values[b].map((side) => side[at(q)])),
          ...(lamplight[b]?.map((channel) => channel[at(q)]) ?? []),
        ];
        return [corner(0), corner(1), corner(2)];
      },
      twoSided,
      density,
      lamps,
    );
    const { width, height, block } = unwrapped;
    if (unwrapped.density < density)
      console.warn(
        `@drawcall/mesh: the baked map holds ${(unwrapped.density / baking.unit).toPrecision(3)} texels per metre rather than the ${baking.density} asked, to fit its largest size; shadows on large surfaces are softer`,
      );
    const texels = texelsOf(unwrapped.batches, width, height);
    const blur = Math.max(1, Math.round(metres(BOUNCE_BLUR) * unwrapped.density));
    // Each texel traced on its own side, its front's value; inside, the light through the openings sharp, and what
    // bounces in blurred.
    const fronts = (traced: Float32Array) => traced.filter((_, i) => i % 2 === 0);
    const traced = fronts(await tracer.trace(texels.points));
    if (inside) {
      const open = blurred(
        texels,
        fronts(await tracer.trace(texels.points, () => false, false)),
        Math.max(1, Math.round(metres(OPEN_BLUR) * unwrapped.density)),
      );
      const bounced = blurred(
        texels,
        traced.map((value, i) => value - open[i]),
        blur,
      );
      traced.set(open.map((value, i) => value + bounced[i]));
    }
    let channels: Channel[] = [{ traced, encode: sqrtEncoded, white: 1 }];
    let lamplightScale: number | null = null;
    if (lamps) {
      const [direct, bounced] = [await tracer.light(texels.points, "direct"), await tracer.light(texels.points, "bounced")];
      const rgb = [0, 1, 2].map((k) => {
        const spread = blurred(
          texels,
          traced.map((_, i) => bounced[3 * i + k]),
          blur,
        );
        return spread.map((value, i) => value + direct[3 * i + k]);
      });
      const scale = brightest([...rgb, ...unwrapped.batches.flatMap(({ light }) => (light ? [light] : []))]);
      const encode = (value: number) => srgbEncoded(value / scale);
      channels = [...rgb.map((light) => ({ traced: light, encode, white: scale })), ...channels];
      lamplightScale = scale;
      for (const batch of unwrapped.batches) encodeLamplight(batch, scale);
    }
    const levels = levelsOf(texels, channels, block);
    const byBatch = new Map(receivers.map((batch, i) => [batch, turnedBack(unwrapped.batches[i].batch)]));
    return { batches: batches.map((batch) => byBatch.get(batch) ?? batch), map: { width, height, channels: lamps ? 4 : 1, levels, lamplightScale, inside } };
  } finally {
    tracer.destroy();
  }
}

/**
 * Per triangle of `batch`, 1 for those of a mesh, a part of it whose triangles share vertices, whose median triangle's
 * longest side is at most `small`, which take their values at their vertices, else 0.
 */
function denseTriangles(batch: BatchData, small: number): Uint8Array {
  const { index } = batch;
  const root = Uint32Array.from({ length: batch.position.length / 3 }, (_, v) => v);
  const find = (v: number): number => {
    while (root[v] !== v) v = root[v] = root[root[v]];
    return v;
  };
  for (let i = 0; i < index.length; i += 3) for (const q of [1, 2]) root[find(index[i + q])] = find(index[i]);
  const longest = longestSides(batch);
  const meshes = new Map<number, number[]>();
  longest.forEach((length, t) => {
    const mesh = find(index[3 * t]);
    meshes.get(mesh)?.push(length) ?? meshes.set(mesh, [length]);
  });
  const isDense = new Map([...meshes].map(([mesh, lengths]) => [mesh, lengths.sort((a, b) => a - b)[lengths.length >> 1] <= small]));
  return Uint8Array.from(longest, (_, t) => (isDense.get(find(index[3 * t])) ? 1 : 0));
}

/** `unwrapped`'s lamplight at its vertices written as `lamplight`, sRGB-encoded over 0 to `scale`, a charted vertex's 1. */
function encodeLamplight(unwrapped: UnwrappedBatch, scale: number): void {
  const { light } = unwrapped;
  if (!light) return;
  unwrapped.batch = {
    ...unwrapped.batch,
    lamplight: Uint8Array.from({ length: (light.length / 3) * 4 }, (_, i) => {
      const value = light[(i >> 2) * 3 + (i % 4)];
      return i % 4 === 3 || Number.isNaN(value) ? 255 : byteOf(value / scale, srgbEncoded);
    }),
  };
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
 * `batches` with their triangles longer than `small`, halved round by round until each takes one AO throughout,
 * as `evenTriangles` finds, or is no longer than `CHARTED` radii: a large surface is cut finely only near what darkens
 * it. Each batch comes back with the AO of each triangle even throughout.
 */
async function divide(
  batches: BatchData[],
  small: number,
  twoSided: (batch: number) => boolean,
  tracer: Tracer,
  radius: number,
): Promise<{ batch: BatchData; even: Map<number, Sides> }[]> {
  let divided = batches.map((batch) => ({ batch, even: new Map<number, Sides>(), sampled: new Uint8Array(batch.index.length / 3) }));
  for (;;) {
    const lengths = divided.map(({ batch }) => longestSides(batch));
    const sampling = (b: number, t: number) => !divided[b].sampled[t] && lengths[b][t] > small && lengths[b][t] <= SAMPLED * radius;
    const found = await evenTriangles(
      divided.map(({ batch }) => batch),
      sampling,
      twoSided,
      tracer,
      radius,
    );
    divided.forEach(({ even, sampled }, b) => {
      for (const [t, value] of found[b]) even.set(t, value);
      for (let t = 0; t < sampled.length; t++) if (sampling(b, t)) sampled[t] = 1;
    });
    const split = (b: number, t: number) => lengths[b][t] > small && lengths[b][t] > CHARTED * radius && !divided[b].even.has(t);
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
