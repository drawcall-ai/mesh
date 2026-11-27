import type { AOMapData, BatchData } from "@drawcall/merge";
import type { AOOptions } from "./options.ts";
import { aoMapOf, texelsOf } from "./texels.ts";
import { occluders } from "./trace/occluders.ts";
import { Tracer } from "./trace/tracer.ts";
import { unwrap } from "./unwrap.ts";

/** The share of a texel's rays meeting a back face first past which it lies inside a solid, hidden. */
const HIDDEN = 0.5;
/** Texels traced per call, which bounds the GPU buffers of a call. */
const CHUNK = 1 << 20;

/**
 * Bake ambient occlusion into an AO map over the opaque table batches of a merged mesh on `device`, with options
 * `resolveAO` gave: the batches are unwrapped into it, their vertices split on its chart seams, and every texel is
 * traced at its centre. Large triangles no occluder comes within the radius of, such as a ground's far part, get
 * almost no texels, since their AO is 1 throughout. Every opaque batch occludes; transparent batches, and batches of
 * materials kept as they are, pass unchanged.
 */
export async function bakeAO(
  batches: BatchData[],
  device: GPUDevice,
  { radius, density }: Required<AOOptions>,
): Promise<{ batches: BatchData[]; aoMap: AOMapData }> {
  const opaque = batches.filter((batch) => !transparent(batch));
  const receivers = opaque.filter((batch) => batch.materialId);
  const open = openTriangles(receivers, opaque, radius);
  const unwrapped = await unwrap(receivers, (b, t) => open[b].has(t), density);
  const { width, height } = unwrapped;
  const texels = texelsOf(unwrapped.batches, width, height, radius * 0.0005);
  const tracer = new Tracer(device, occluders(opaque, 2 * radius));
  const traced = new Float32Array((texels.points.length / 6) * 2);
  try {
    for (let first = 0; first * 6 < texels.points.length; first += CHUNK)
      traced.set(await tracer.trace(texels.points.slice(first * 6, (first + CHUNK) * 6), radius), first * 2);
  } finally {
    tracer.destroy();
  }
  const byBatch = new Map(receivers.map((batch, i) => [batch, unwrapped.batches[i]]));
  return { batches: batches.map((batch) => byBatch.get(batch) ?? batch), aoMap: { width, height, texels: aoMapOf(texels, traced, HIDDEN) } };
}

/**
 * Per receiver, its triangles of more than radius² that no occluder comes near: none outside their plane and in front
 * of it has a box within the radius of theirs. AO there is 1, as no ray meets anything within the radius. The test
 * is conservative, boxes only, so it may miss an open triangle but never takes an occluded one for open.
 */
function openTriangles(receivers: BatchData[], occluders: BatchData[], radius: number): Set<number>[] {
  const boxes: number[] = [],
    corners: number[] = [];
  for (const { position: p, index } of occluders)
    for (let t = 0; t < index.length; t += 3) {
      const vertices = [index[t], index[t + 1], index[t + 2]].flatMap((v) => [p[3 * v], p[3 * v + 1], p[3 * v + 2]]);
      corners.push(...vertices);
      for (let k = 0; k < 3; k++) boxes.push(Math.min(vertices[k], vertices[3 + k], vertices[6 + k]), Math.max(vertices[k], vertices[3 + k], vertices[6 + k]));
    }
  return receivers.map(({ position: p, index }) => {
    const open = new Set<number>();
    for (let t = 0; t < index.length / 3; t++) {
      const [a, b, c] = [0, 1, 2].map((q) => [0, 1, 2].map((k) => p[3 * index[3 * t + q] + k]));
      const u = [0, 1, 2].map((k) => b[k] - a[k]),
        v = [0, 1, 2].map((k) => c[k] - a[k]);
      const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
      const length = Math.hypot(...n);
      if (length / 2 <= radius * radius) continue;
      const normal = n.map((x) => x / length),
        offset = normal[0] * a[0] + normal[1] * a[1] + normal[2] * a[2];
      const lo = [0, 1, 2].map((k) => Math.min(a[k], b[k], c[k]) - radius),
        hi = [0, 1, 2].map((k) => Math.max(a[k], b[k], c[k]) + radius);
      let near = false;
      for (let o = 0; o < boxes.length / 6 && !near; o++) {
        if ([0, 1, 2].some((k) => boxes[6 * o + 2 * k] > hi[k] || boxes[6 * o + 2 * k + 1] < lo[k])) continue;
        const heights = [0, 1, 2].map(
          (q) => normal[0] * corners[9 * o + 3 * q] + normal[1] * corners[9 * o + 3 * q + 1] + normal[2] * corners[9 * o + 3 * q + 2] - offset,
        );
        // In its plane, as the triangle itself and its neighbours of one flat face, or wholly behind it.
        near = heights.some((h) => h > 1e-4 * radius);
      }
      if (!near) open.add(t);
    }
    return open;
  });
}

function transparent({ material }: BatchData): boolean {
  return "state" in material ? material.state.transparent === true : material.kept.transparent === true;
}
