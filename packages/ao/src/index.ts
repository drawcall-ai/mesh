import type { AOMapData, BatchData } from "@drawcall/merge";
import type { AOOptions } from "./options.ts";
import { aoMapOf, texelsOf } from "./texels.ts";
import { occluders } from "./trace/occluders.ts";
import { Tracer } from "./trace/tracer.ts";
import { unwrap } from "./unwrap.ts";

/** The share of a texel's rays meeting a back face first past which it lies inside a solid, hidden. */
const HIDDEN = 0.5;
/** Points traced per call, which bounds the GPU buffers of a call. */
const CHUNK = 1 << 20;

/**
 * Bake ambient occlusion into an AO map over the opaque table batches of a merged mesh on `device`, with options
 * `resolveAO` gave: the batches are unwrapped into it, their vertices split on its chart seams, and every texel is
 * traced at its centre. Triangles no ray from escapes the scene, such as rooms seen only through windows, get a
 * quarter of the density. Every opaque batch occludes; transparent batches, and batches of materials kept as they
 * are, pass unchanged.
 */
export async function bakeAO(
  batches: BatchData[],
  device: GPUDevice,
  { radius, density }: Required<AOOptions>,
): Promise<{ batches: BatchData[]; aoMap: AOMapData }> {
  const opaque = batches.filter((batch) => !transparent(batch));
  const receivers = opaque.filter((batch) => batch.materialId);
  const offset = radius * 0.0005;
  const tracer = new Tracer(device, occluders(opaque, 2 * radius));
  try {
    const trace = async (points: Float32Array<ArrayBuffer>, within: number) => {
      const traced = new Float32Array((points.length / 6) * 2);
      for (let first = 0; first * 6 < points.length; first += CHUNK)
        traced.set(await tracer.trace(points.slice(first * 6, (first + CHUNK) * 6), within), first * 2);
      return traced;
    };
    // Whether any ray from each triangle's centre leaves the scene.
    const centres = receivers.map((batch) => centresOf(batch, offset));
    const escapes = await trace(concatenated(centres), 2 * extentOf(opaque));
    const firsts = centres.map((_, i) => centres.slice(0, i).reduce((sum, points) => sum + points.length / 6, 0));
    const unwrapped = await unwrap(receivers, (b, t) => escapes[2 * (firsts[b] + t)] === 0, density);
    const texels = texelsOf(unwrapped.batches, unwrapped.size, offset);
    const traced = await trace(texels.points, radius);
    const byBatch = new Map(receivers.map((batch, i) => [batch, unwrapped.batches[i]]));
    return {
      batches: batches.map((batch) => byBatch.get(batch) ?? batch),
      aoMap: { size: unwrapped.size, texels: aoMapOf(texels, traced, HIDDEN) },
    };
  } finally {
    tracer.destroy();
  }
}

function transparent({ material }: BatchData): boolean {
  return "state" in material ? material.state.transparent === true : material.kept.transparent === true;
}

/** Per triangle of `batch` its centre, `offset` off it along its face's normal, and that normal. */
function centresOf({ position: p, index }: BatchData, offset: number): Float32Array<ArrayBuffer> {
  const out = new Float32Array((index.length / 3) * 6);
  for (let t = 0; t < index.length / 3; t++) {
    const [a, b, c] = [index[3 * t], index[3 * t + 1], index[3 * t + 2]];
    const u = [0, 1, 2].map((k) => p[3 * b + k] - p[3 * a + k]),
      v = [0, 1, 2].map((k) => p[3 * c + k] - p[3 * a + k]);
    const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    const length = Math.hypot(...n) || 1;
    for (let k = 0; k < 3; k++) {
      out[6 * t + 3 + k] = n[k] / length;
      out[6 * t + k] = (p[3 * a + k] + p[3 * b + k] + p[3 * c + k]) / 3 + (offset * n[k]) / length;
    }
  }
  return out;
}

function concatenated(arrays: Float32Array[]): Float32Array<ArrayBuffer> {
  const out = new Float32Array(arrays.reduce((sum, array) => sum + array.length, 0));
  let at = 0;
  for (const array of arrays) {
    out.set(array, at);
    at += array.length;
  }
  return out;
}

/** The diagonal of the box around `batches`. */
function extentOf(batches: BatchData[]): number {
  const min = [Infinity, Infinity, Infinity],
    max = [-Infinity, -Infinity, -Infinity];
  for (const { position } of batches)
    for (let i = 0; i < position.length; i++) {
      min[i % 3] = Math.min(min[i % 3], position[i]);
      max[i % 3] = Math.max(max[i % 3], position[i]);
    }
  return Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) || 1;
}
