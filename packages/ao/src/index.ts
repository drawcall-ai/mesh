import type { AOMapData, BatchData } from "@drawcall/merge";
import { BackSide, DoubleSide } from "three/webgpu";
import type { AOOptions } from "./options.ts";
import { cut, mend } from "./cut.ts";
import { evenTriangles } from "./even.ts";
import { openTriangles } from "./open.ts";
import { aoMapOf, texelsOf } from "./texels.ts";
import { occluders } from "./trace/occluders.ts";
import { Tracer } from "./trace/tracer.ts";
import { LEVELS, unwrap, type Corners } from "./unwrap.ts";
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
 * 2. Triangles no occluder comes within the radius of, such as most of a large ground, take AO 1 at their corners.
 * 3. Triangles no longer than `SMALL` texels are traced at their vertices and take that AO at their corners.
 * 4. Samples over the larger ones are traced: those dark throughout, such as the undersides of tiles, take AO 0 at
 *    their corners, and those inside a solid throughout 1.
 * 5. The rest are unwrapped into charts, their vertices split on chart seams, and every texel bilinear filtering reads
 *    is traced, then filled and averaged into mip levels.
 *
 * Double-sided batches are traced from both sides, and take the brighter side open to the air. Every opaque batch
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
  const pieces = mend(cut(receivers.map(turnedBack), 2 * radius), radius);
  const open = openTriangles(pieces, opaque, radius);
  const small = pieces.map((batch) => smallTriangles(batch, SMALL / density));
  const tracer = new Tracer(device, occluders(opaque, opaqueCoverage, 2 * radius), radius);
  const twoSided = (b: number) => side(pieces[b]) === DoubleSide;
  try {
    const traced = (b: number, t: number) => !open[b].has(t) && small[b][t] === 1;
    const even = await evenTriangles(pieces, (b, t) => !open[b].has(t) && !small[b][t], twoSided, tracer, radius);
    const vertices = await vertexAO(pieces, traced, twoSided, tracer);
    const cornered = (b: number, t: number): Corners | null => {
      const value = open[b].has(t) ? 1 : even[b].get(t);
      if (value !== undefined) return [value, value, value];
      if (!traced(b, t)) return null;
      const { index } = pieces[b];
      return [vertices[b][index[3 * t]], vertices[b][index[3 * t + 1]], vertices[b][index[3 * t + 2]]];
    };
    const unwrapped = await unwrap(pieces, cornered, density);
    const { width, height, block } = unwrapped;
    if (unwrapped.density < density)
      console.warn(
        `@drawcall/mesh: the AO map holds ${unwrapped.density.toPrecision(3)} texels per unit rather than the ${density} asked, to fit its largest size; contact shadows on large surfaces are softer`,
      );
    const texels = texelsOf(unwrapped.batches, width, height, twoSided);
    const rays = await tracer.trace(texels.points, (point) => texels.bothSides[point] === 1);
    const byBatch = new Map(receivers.map((batch, i) => [batch, turnedBack(unwrapped.batches[i].batch)]));
    return {
      batches: batches.map((batch) => byBatch.get(batch) ?? batch),
      aoMap: { width, height, levels: aoMapOf(texels, rays, block, LEVELS) },
    };
  } finally {
    tracer.destroy();
  }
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
