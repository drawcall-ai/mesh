import type { BakeInput, BakedMap, BatchData } from "@drawcall/merge";
import { BackSide, DoubleSide } from "three/webgpu";
import type { Baking } from "./options.ts";
import { halve, mend } from "./remesh.ts";
import { evenTriangles, type Sides } from "./even.ts";
import { blurred, levelsOf, texelsOf, type Texels } from "./texels.ts";
import { occluders } from "./trace/occluders.ts";
import { Tracer } from "./trace/tracer.ts";
import { unwrap, type Block, type Corners, type UnwrappedBatch } from "./unwrap.ts";
import { vertexValues } from "./vertices.ts";

/**
 * Texels of the map's density that a triangle's longest side spans at most to take its AO at its corners rather than
 * from texels of its own, as the triangles of a finely tessellated model do: texels inside so small a triangle would
 * add little its corners miss, while its chart, padded at every level, would cost several times its texels.
 */
const SMALL = 4;
/** How far off its surface, as a share of the radius, a point traces, so as not to meet its own surface. */
const OFFSET = 0.0005;
/** How near a lamp, as a share of the radius, light bounced off a surface counts it: 25 cm in metres. */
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
  // An interior's rays reach as far as it spans, and count as open once they leave it.
  const reach = interior ? extentOf(opaque) : radius;
  const tracer = new Tracer(device, occluders(opaque, opaqueCoverage, albedo, 2 * radius), reach, radius * OFFSET, lit ? lights : [], radius * NEAR);
  const twoSided = (b: number) => side(turned[b]) === DoubleSide;
  try {
    // A lamp's light varies over a surface whatever its AO does: lit, only triangles inside solids take one value.
    const even = (sides: Sides) => !lit || sides.every(Number.isNaN);
    const divided = await divide(turned, (longest) => longest > SMALL / density, even, twoSided, tracer, radius);
    const mended = divided.map(({ batch }) => mend(batch, radius));
    const pieces = mended.map(({ batch }) => batch);
    const small = pieces.map((batch) => longestSides(batch).map((longest) => (longest <= SMALL / density ? 1 : 0)));
    const atCorners = (b: number, t: number) => small[b][t] === 1;
    const ao = await vertexValues(pieces, atCorners, twoSided, async (points, sides) => ({ values: await tracer.trace(points, (p) => sides[p]), channels: 2 }));
    const light = lit
      ? await vertexValues(
          pieces,
          atCorners,
          () => false,
          async (points) => ({ values: await tracer.light(points), channels: 3 }),
        )
      : [];
    // The corners' light encoded over 0 to the brightest of them, until the map's brightest texel is known.
    const cornerScale = lit ? brightest(light.flat()) : 1;
    const unwrapped = await unwrap(
      pieces,
      (b, t): Corners | null => {
        const sides = divided[b].even.get(mended[b].origins[t]);
        const { index } = pieces[b];
        const corner = (q: number) => [
          ...(sides?.map((v) => (Number.isNaN(v) ? 1 : v)) ?? ao[b].map((values) => values[index[3 * t + q]])),
          ...(light[b]?.map((values) => encode(values[index[3 * t + q]] / cornerScale)) ?? []),
        ];
        return sides || small[b][t] ? [corner(0), corner(1), corner(2)] : null;
      },
      twoSided,
      density,
      lit,
    );
    const { width, height, block } = unwrapped;
    if (unwrapped.density < density)
      console.warn(
        `@drawcall/mesh: the AO map holds ${unwrapped.density.toPrecision(3)} texels per unit rather than the ${density} asked, to fit its largest size; contact shadows on large surfaces are softer`,
      );
    const texels = texelsOf(unwrapped.batches, width, height);
    // Each texel's surface traced on its own side, its front's AO.
    const rays = (await tracer.trace(texels.points)).filter((_, i) => i % 2 === 0);
    const levels = levelsOf(texels, rays, block);
    stitch(unwrapped.batches, levels[0], width, height);
    let lightmap: BakedMap["lightmap"] = null;
    if (lit) {
      // Bounced light, which varies slowly, blurred over a few centimetres to even out its rays' noise.
      const [direct, bounced] = [await tracer.light(texels.points, "direct"), await tracer.light(texels.points, "bounced")];
      const count = direct.length / 3;
      const blur = Math.max(1, Math.round(BOUNCE_BLUR * radius * unwrapped.density));
      const spread = [0, 1, 2].map((k) =>
        blurred(
          texels,
          Float32Array.from({ length: count }, (_, i) => bounced[3 * i + k]),
          blur,
        ),
      );
      const light = direct.map((value, i) => value + spread[i % 3][Math.floor(i / 3)]);
      const scale = Math.max(cornerScale, brightest([light]));
      // The corners' light, encoded over 0 to their own brightest, scaled to the map's by the white block's.
      lightmap = { scale, levels: lightmapOf(texels, rays, light, scale, block, cornerScale / scale) };
    }
    const byBatch = new Map(receivers.map((batch, i) => [batch, turnedBack(unwrapped.batches[i].batch)]));
    return { batches: batches.map((batch) => byBatch.get(batch) ?? batch), map: { width, height, channels: 1, levels, lightmap } };
  } finally {
    tracer.destroy();
  }
}

/** The lamps' `light` at `texels`, unknown where their AO `rays` is, as RGBA levels encoded over 0 to `scale`, the white block `white`. */
function lightmapOf(texels: Texels, rays: Float32Array, light: Float32Array, scale: number, block: Block, white: number): Uint8Array<ArrayBuffer>[] {
  const [red, green, blue] = [0, 1, 2].map((k) =>
    levelsOf(
      { ...texels, charts: texels.charts.slice() },
      Float32Array.from(rays, (ao, i) => (Number.isNaN(ao) ? NaN : light[3 * i + k] / scale)),
      block,
      encode,
      white,
    ),
  );
  return red.map((level, l) => {
    const rgba = new Uint8Array(level.length * 4).fill(255);
    for (let i = 0; i < level.length; i++) [rgba[4 * i], rgba[4 * i + 1], rgba[4 * i + 2]] = [level[i], green[l][i], blue[l][i]];
    return rgba;
  });
}

/** How far bounced light in the lightmap is blurred across, as a share of the radius: 12 cm in metres. */
const BOUNCE_BLUR = 0.12;

/** Of the light this many parts in a thousand, the brightest, are clipped: what a bulb sheds on its own shade would else leave the rest of a room a few levels of a byte. */
const CLIPPED = 10;

/** The brightest of `values` but the CLIPPED share, at least a little more than none. */
function brightest(values: ArrayLike<number>[]): number {
  const known = Float32Array.from(values.flatMap((list) => Array.from(list).filter((v) => v > 0))).sort();
  return Math.max(known[Math.floor((known.length - 1) * (1 - CLIPPED / 1000))] ?? 0, 1e-6);
}

/** Linear light from 0 to 1 sRGB-encoded, which keeps a lamp's dim reaches from banding in a byte. */
const encode = (linear: number) => (linear <= 0.0031308 ? linear * 12.92 : 1.055 * linear ** (1 / 2.4) - 0.055);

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
 * Each vertex of `batches` that takes its AO at its corner but shares its position and normal with a charted vertex
 * given the AO map's there on each side, as the GPU filters its finest level `texels`, so that the AO is continuous
 * across the seam; across a crease, where normals differ, AO may step.
 */
function stitch(batches: UnwrappedBatch[], texels: Uint8Array, width: number, height: number): void {
  const key = (p: Float32Array, n: Float32Array, v: number) => `${p[3 * v]} ${p[3 * v + 1]} ${p[3 * v + 2]} ${n[3 * v]} ${n[3 * v + 1]} ${n[3 * v + 2]}`;
  const texel = (x: number, y: number) => texels[Math.min(height - 1, Math.max(0, y)) * width + Math.min(width - 1, Math.max(0, x))];
  for (const side of [0, 1]) {
    const places = new Map<string, [number, number]>();
    const sided = batches.map(({ batch, charts, backCharts }) => {
      const uvs = side ? batch.bakedBackUv : batch.bakedUv;
      const triangleCharts = side ? backCharts : charts;
      const charted = new Uint8Array(batch.position.length / 3);
      triangleCharts?.forEach((chart, t) => {
        if (chart >= 0) for (let q = 0; q < 3; q++) charted[batch.index[3 * t + q]] = 1;
      });
      if (uvs) charted.forEach((flag, v) => flag && places.set(key(batch.position, batch.normal, v), [uvs[2 * v] / 65535, uvs[2 * v + 1] / 65535]));
      return charted;
    });
    batches.forEach(({ batch: { position, normal, baked } }, b) => {
      if (!baked) return;
      sided[b].forEach((flag, v) => {
        const place = flag ? undefined : places.get(key(position, normal, v));
        if (!place) return;
        // Bilinear, between the four texel centres around the point.
        const [x, y] = [place[0] * width - 0.5, place[1] * height - 0.5];
        const [x0, y0] = [Math.floor(x), Math.floor(y)];
        const [fx, fy] = [x - x0, y - y0];
        const top = texel(x0, y0) * (1 - fx) + texel(x0 + 1, y0) * fx;
        const bottom = texel(x0, y0 + 1) * (1 - fx) + texel(x0 + 1, y0 + 1) * fx;
        baked[4 * v + side] = Math.round(top * (1 - fy) + bottom * fy);
      });
    });
  }
}

/** The side a table batch draws, or none for a batch of a material kept as it is. */
const side = ({ material }: BatchData) => ("state" in material ? material.state.side : undefined);

/** `batch` turned around if it draws its back faces alone, which it shows: its triangles wound the other way and its normals reversed. */
function turnedBack(batch: BatchData): BatchData {
  if (side(batch) !== BackSide) return batch;
  const index = batch.index.slice();
  for (let t = 0; t < index.length; t += 3) [index[t + 1], index[t + 2]] = [index[t + 2], index[t + 1]];
  return { ...batch, index, normal: batch.normal.map((n) => -n) };
}

function transparent({ material }: BatchData): boolean {
  return "state" in material ? material.state.transparent === true : material.kept.transparent === true;
}
