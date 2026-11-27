import type { BakedMap, BatchData } from "@drawcall/merge";
import { BackSide, DoubleSide } from "three/webgpu";
import type { AOOptions } from "./options.ts";
import { halve, mend } from "./remesh.ts";
import { evenTriangles, type Sides } from "./even.ts";
import { levelsOf, texelsOf } from "./texels.ts";
import { occluders } from "./trace/occluders.ts";
import { Tracer } from "./trace/tracer.ts";
import { unwrap, type Corners, type UnwrappedBatch } from "./unwrap.ts";
import { vertexAO } from "./vertices.ts";

/**
 * Texels of the map's density that a triangle's longest side spans at most to take its AO at its corners rather than
 * from texels of its own, as the triangles of a finely tessellated model do: texels inside so small a triangle would
 * add little its corners miss, while its chart, padded at every level, would cost several times its texels.
 */
const SMALL = 4;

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
export async function bakeAO(
  batches: BatchData[],
  coverage: (Float32Array | null)[],
  device: GPUDevice,
  { radius, density }: Required<AOOptions>,
): Promise<{ batches: BatchData[]; map: BakedMap }> {
  const opaque = batches.filter((batch) => !transparent(batch));
  const opaqueCoverage = batches.flatMap((batch, b) => (transparent(batch) ? [] : [coverage[b]]));
  const receivers = opaque.filter((batch) => batch.materialId);
  // Back-sided batches turned to face the way they show, and turned back once baked.
  const turned = receivers.map(turnedBack);
  const tracer = new Tracer(device, occluders(opaque, opaqueCoverage, 2 * radius), radius);
  const twoSided = (b: number) => side(turned[b]) === DoubleSide;
  try {
    const divided = await divide(turned, (longest) => longest > SMALL / density, twoSided, tracer, radius);
    const mended = divided.map(({ batch }) => mend(batch, radius));
    const pieces = mended.map(({ batch }) => batch);
    const small = pieces.map((batch) => longestSides(batch).map((longest) => (longest <= SMALL / density ? 1 : 0)));
    const vertices = await vertexAO(pieces, (b, t) => small[b][t] === 1, twoSided, tracer);
    const unwrapped = await unwrap(
      pieces,
      (b, t): Corners | null => {
        const even = divided[b].even.get(mended[b].origins[t]);
        if (even) return [...even, ...even, ...even];
        if (!small[b][t]) return null;
        const { index } = pieces[b];
        return [0, 1, 2].flatMap((q) => vertices[b].map((side) => side[index[3 * t + q]]));
      },
      density,
    );
    const { width, height, block } = unwrapped;
    if (unwrapped.density < density)
      console.warn(
        `@drawcall/mesh: the AO map holds ${unwrapped.density.toPrecision(3)} texels per unit rather than the ${density} asked, to fit its largest size; contact shadows on large surfaces are softer`,
      );
    const texels = texelsOf(unwrapped.batches, width, height, twoSided);
    const rays = await tracer.trace(texels.points, (point) => texels.bothSides[point] === 1);
    const levels = [0, 1].map((side) =>
      levelsOf(
        texels,
        rays.filter((_, i) => i % 2 === side),
        block,
      ),
    );
    stitch(unwrapped.batches, levels, width, height);
    const byBatch = new Map(receivers.map((batch, i) => [batch, turnedBack(unwrapped.batches[i].batch)]));
    return { batches: batches.map((batch) => byBatch.get(batch) ?? batch), map: { width, height, channels: 1, levels } };
  } finally {
    tracer.destroy();
  }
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
      for (const [t, value] of found[b]) even.set(t, value);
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
 * given the AO map's there, as the GPU filters its finest level `texels`, so that the AO is continuous across the seam;
 * across a crease, where normals differ, AO may step.
 */
function stitch(batches: UnwrappedBatch[], levels: Uint8Array[][], width: number, height: number): void {
  const key = (p: Float32Array, n: Float32Array, v: number) => `${p[3 * v]} ${p[3 * v + 1]} ${p[3 * v + 2]} ${n[3 * v]} ${n[3 * v + 1]} ${n[3 * v + 2]}`;
  const charted = batches.map(({ batch, charts }) => {
    const flags = new Uint8Array(batch.position.length / 3);
    charts.forEach((chart, t) => {
      if (chart >= 0) for (let q = 0; q < 3; q++) flags[batch.index[3 * t + q]] = 1;
    });
    return flags;
  });
  const places = new Map<string, [number, number]>();
  batches.forEach(({ batch: { position, normal, bakedUv } }, b) => {
    if (!bakedUv) return;
    charted[b].forEach((flag, v) => {
      if (flag) places.set(key(position, normal, v), [bakedUv[2 * v] / 65535, bakedUv[2 * v + 1] / 65535]);
    });
  });
  const texel = (x: number, y: number, side: number) => levels[side][0][Math.min(height - 1, Math.max(0, y)) * width + Math.min(width - 1, Math.max(0, x))];
  batches.forEach(({ batch: { position, normal, baked } }, b) => {
    if (!baked) return;
    charted[b].forEach((flag, v) => {
      const place = flag ? undefined : places.get(key(position, normal, v));
      if (!place) return;
      // Bilinear, between the four texel centres around the point.
      const [x, y] = [place[0] * width - 0.5, place[1] * height - 0.5];
      const [x0, y0] = [Math.floor(x), Math.floor(y)];
      const [fx, fy] = [x - x0, y - y0];
      for (const side of [0, 1]) {
        const top = texel(x0, y0, side) * (1 - fx) + texel(x0 + 1, y0, side) * fx;
        const bottom = texel(x0, y0 + 1, side) * (1 - fx) + texel(x0 + 1, y0 + 1, side) * fx;
        baked[4 * v + side] = Math.round(top * (1 - fy) + bottom * fy);
      }
    });
  });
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
