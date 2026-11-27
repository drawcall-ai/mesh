import type { AOMapData, BatchData } from "@drawcall/merge";
import type { AOOptions } from "./options.ts";
import { cut, mend } from "./cut.ts";
import { blockedTriangles } from "./blocked.ts";
import { openTriangles } from "./open.ts";
import { aoMapOf, texelsOf } from "./texels.ts";
import { occluders } from "./trace/occluders.ts";
import { Tracer } from "./trace/tracer.ts";
import { LEVELS, WHITE, unwrap } from "./unwrap.ts";

/** The share of a texel's rays meeting a back face first past which it lies inside a solid, hidden. */
const HIDDEN = 0.5;
/** How far off its surface, as a share of the radius, a point traces, so as not to meet its own surface. */
const OFFSET = 0.0005;
/** Texels traced per call, which bounds the GPU buffers of a call. */
const CHUNK = 1 << 20;

/**
 * Bake ambient occlusion into an AO map over the opaque table batches of a merged mesh on `device`, with options
 * `resolveAO` gave. Triangles larger than four radii are cut on a grid two radii wide, then T-junctions within a batch
 * split and sliver triangles left out, so that surfaces unwrap joined. The parts no occluder comes within the radius
 * of, whose AO is 1 throughout, such as most of a large ground, share one white block. The rest are unwrapped into charts, their
 * vertices split on chart seams, and every texel bilinear filtering reads is traced. Every opaque batch occludes;
 * transparent batches, and batches of materials kept as they are, pass unchanged.
 */
export async function bakeAO(
  batches: BatchData[],
  device: GPUDevice,
  { radius, density }: Required<AOOptions>,
): Promise<{ batches: BatchData[]; aoMap: AOMapData }> {
  const opaque = batches.filter((batch) => !transparent(batch));
  const receivers = opaque.filter((batch) => batch.materialId);
  const pieces = mend(cut(receivers, 2 * radius), radius);
  const open = openTriangles(pieces, opaque, radius);
  const tracer = new Tracer(device, occluders(opaque, 2 * radius));
  try {
    const blocked = await blockedTriangles(pieces, open, tracer, radius, radius * OFFSET, HIDDEN);
    const unwrapped = await unwrap(pieces, (b, t) => (open[b].has(t) ? "white" : (blocked[b].get(t) ?? null)), density);
    const { width, height, blocks } = unwrapped;
    const texels = texelsOf(unwrapped.batches, width, height, radius * OFFSET);
    const traced = new Float32Array((texels.points.length / 6) * 2);
    for (let first = 0; first * 6 < texels.points.length; first += CHUNK)
      traced.set(await tracer.trace(texels.points.slice(first * 6, (first + CHUNK) * 6), radius), first * 2);
    const byBatch = new Map(receivers.map((batch, i) => [batch, unwrapped.batches[i].batch]));
    return {
      batches: batches.map((batch) => byBatch.get(batch) ?? batch),
      aoMap: { width, height, levels: aoMapOf(texels, traced, HIDDEN, blocks, WHITE, LEVELS) },
    };
  } finally {
    tracer.destroy();
  }
}

function transparent({ material }: BatchData): boolean {
  return "state" in material ? material.state.transparent === true : material.kept.transparent === true;
}
