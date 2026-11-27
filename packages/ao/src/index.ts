import type { AOMapData, BatchData } from "@drawcall/merge";
import { BackSide, DoubleSide } from "three/webgpu";
import type { AOOptions } from "./options.ts";
import { cut, mend, type Pieces } from "./cut.ts";
import { evenTriangles } from "./even.ts";
import { aoMapOf, texelsOf } from "./texels.ts";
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
 * 1. Triangles larger than four radii are cut on a grid two radii wide; then T-junctions within a batch are split and
 *    sliver triangles left out, so that surfaces unwrap joined.
 * 2. Triangles no longer than `SMALL` texels are traced at their vertices and take that AO at their corners.
 * 3. Samples over the larger ones are traced: those open throughout, no ray meeting anything, such as most of a large
 *    ground, and those inside a solid throughout take AO 1 at their corners, and those dark throughout, such as the
 *    undersides of tiles, 0. A triangle the grid cut whose pieces all take one AO so is drawn whole again.
 * 4. The rest are unwrapped into charts, their vertices split on chart seams, and every texel bilinear filtering reads
 *    is traced, then filled and averaged into mip levels. Corner AO next to a chart takes the map's AO there.
 *
 * Double-sided batches take the AO of their front, or of their back where the front is enclosed. Every opaque batch
 * occludes, an alpha-tested one by the share of each triangle `coverage` gives; transparent batches, and batches of
 * materials kept as they are, pass unchanged.
 */
export async function bakeAO(
  batches: BatchData[],
  coverage: (Float32Array | null)[],
  device: GPUDevice,
  { radius, density }: Required<AOOptions>,
): Promise<{ batches: BatchData[]; aoMap: AOMapData }> {
  const opaque = batches.filter((batch) => !transparent(batch));
  const opaqueCoverage = batches.flatMap((batch, b) => (transparent(batch) ? [] : [coverage[b]]));
  const receivers = opaque.filter((batch) => batch.materialId);
  // Back-sided batches turned to face the way they show, and turned back once baked.
  const turned = receivers.map(turnedBack);
  const remeshed = mend(cut(turned, 2 * radius), radius);
  const pieces = remeshed.map(({ batch }) => batch);
  const small = pieces.map((batch) => smallTriangles(batch, SMALL / density));
  const tracer = new Tracer(device, occluders(opaque, opaqueCoverage, 2 * radius), radius);
  const twoSided = (b: number) => side(pieces[b]) === DoubleSide;
  try {
    const even = await evenTriangles(pieces, (b, t) => !small[b][t], twoSided, tracer, radius);
    const vertices = await vertexAO(pieces, (b, t) => small[b][t] === 1, twoSided, tracer);
    const restored = remeshed.map((piece, b) =>
      restore(turned[b], piece, (t) => {
        const value = even[b].get(t);
        if (value !== undefined) return [value, value, value];
        if (!small[b][t]) return null;
        const { index } = pieces[b];
        return [vertices[b][index[3 * t]], vertices[b][index[3 * t + 1]], vertices[b][index[3 * t + 2]]];
      }),
    );
    const unwrapped = await unwrap(
      restored.map(({ batch }) => batch),
      (b, t) => restored[b].corners[t],
      density,
    );
    const { width, height, block } = unwrapped;
    if (unwrapped.density < density)
      console.warn(
        `@drawcall/mesh: the AO map holds ${unwrapped.density.toPrecision(3)} texels per unit rather than the ${density} asked, to fit its largest size; contact shadows on large surfaces are softer`,
      );
    const texels = texelsOf(unwrapped.batches, width, height, twoSided);
    const rays = await tracer.trace(texels.points, (point) => texels.bothSides[point] === 1);
    const levels = aoMapOf(texels, rays, block);
    stitch(unwrapped.batches, levels[0], width, height);
    const byBatch = new Map(receivers.map((batch, i) => [batch, turnedBack(unwrapped.batches[i].batch)]));
    return { batches: batches.map((batch) => byBatch.get(batch) ?? batch), aoMap: { width, height, levels } };
  } finally {
    tracer.destroy();
  }
}

/**
 * The triangles of `pieces`, cut and mended from `source`, with the AO `cornered` gives each at its corners, or null
 * for one to chart, except that the pieces of a source triangle that all take one AO throughout, such as a stretch of
 * open ground, are drawn as that triangle again: the grid cut adds triangles only where AO varies.
 */
function restore(
  source: BatchData,
  { batch, origins }: Pieces,
  cornered: (triangle: number) => Corners | null,
): { batch: BatchData; corners: (Corners | null)[] } {
  const corners = Array.from(origins, (_, t) => cornered(t));
  // Per source triangle the AO all its pieces take throughout, or NaN where they differ or vary.
  const even = new Map<number, number>();
  corners.forEach((c, t) => {
    const value = c && c[0] === c[1] && c[1] === c[2] ? c[0] : NaN;
    const before = even.get(origins[t]);
    even.set(origins[t], before === undefined || before === value ? value : NaN);
  });
  const index: number[] = [];
  const kept: (Corners | null)[] = [];
  const emitted = new Set<number>();
  corners.forEach((c, t) => {
    const origin = origins[t];
    const value = even.get(origin) ?? NaN;
    if (Number.isNaN(value)) {
      index.push(batch.index[3 * t], batch.index[3 * t + 1], batch.index[3 * t + 2]);
      kept.push(c);
    } else if (!emitted.has(origin)) {
      emitted.add(origin);
      // A source triangle's vertices keep their indices among the pieces' vertices.
      index.push(source.index[3 * origin], source.index[3 * origin + 1], source.index[3 * origin + 2]);
      kept.push([value, value, value]);
    }
  });
  return { batch: { ...batch, index: Uint32Array.from(index) }, corners: kept };
}

/**
 * Each vertex of `batches` that takes its AO at its corner but shares its position and normal with a charted vertex
 * given the AO map's there, as the GPU filters its finest level `texels`, so that the AO is continuous across the seam;
 * across a crease, where normals differ, AO may step.
 */
function stitch(batches: UnwrappedBatch[], texels: Uint8Array, width: number, height: number): void {
  const key = (p: Float32Array, n: Float32Array, v: number) => `${p[3 * v]} ${p[3 * v + 1]} ${p[3 * v + 2]} ${n[3 * v]} ${n[3 * v + 1]} ${n[3 * v + 2]}`;
  const charted = batches.map(({ batch, charts }) => {
    const flags = new Uint8Array(batch.position.length / 3);
    charts.forEach((chart, t) => {
      if (chart >= 0) for (let q = 0; q < 3; q++) flags[batch.index[3 * t + q]] = 1;
    });
    return flags;
  });
  const places = new Map<string, [number, number]>();
  batches.forEach(({ batch: { position, normal, aoUv } }, b) => {
    if (!aoUv) return;
    charted[b].forEach((flag, v) => {
      if (flag) places.set(key(position, normal, v), [aoUv[2 * v] / 65535, aoUv[2 * v + 1] / 65535]);
    });
  });
  const texel = (x: number, y: number) => texels[Math.min(height - 1, Math.max(0, y)) * width + Math.min(width - 1, Math.max(0, x))];
  batches.forEach(({ batch: { position, normal, ao } }, b) => {
    if (!ao) return;
    charted[b].forEach((flag, v) => {
      const place = flag ? undefined : places.get(key(position, normal, v));
      if (!place) return;
      // Bilinear, between the four texel centres around the point.
      const [x, y] = [place[0] * width - 0.5, place[1] * height - 0.5];
      const [x0, y0] = [Math.floor(x), Math.floor(y)];
      const [fx, fy] = [x - x0, y - y0];
      const top = texel(x0, y0) * (1 - fx) + texel(x0 + 1, y0) * fx;
      const bottom = texel(x0, y0 + 1) * (1 - fx) + texel(x0 + 1, y0 + 1) * fx;
      ao[v] = Math.round(top * (1 - fy) + bottom * fy);
    });
  });
}

/** Per triangle of `batch`, 1 where its longest side is at most `longest`. */
function smallTriangles({ position: p, index }: BatchData, longest: number): Uint8Array {
  const small = new Uint8Array(index.length / 3);
  const length = (u: number, w: number) => Math.hypot(p[3 * w] - p[3 * u], p[3 * w + 1] - p[3 * u + 1], p[3 * w + 2] - p[3 * u + 2]);
  for (let t = 0; t < small.length; t++) {
    const [a, b, c] = [index[3 * t], index[3 * t + 1], index[3 * t + 2]];
    small[t] = Math.max(length(a, b), length(b, c), length(c, a)) <= longest ? 1 : 0;
  }
  return small;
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
