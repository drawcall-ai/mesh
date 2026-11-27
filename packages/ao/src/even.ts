import type { BatchData } from "@drawcall/merge";
import type { Tracer } from "./trace/tracer.ts";

/** AO below which a triangle's samples count as dark: what the map's bytes store as 0 to 3. */
const DARK = 4 / 255;
/** Samples per radius along a triangle's longest side, and at most along it. */
const [PER_RADIUS, MOST] = [4, 8];

/**
 * Per receiver, its triangles, of those `open` leaves, that every sample traces dark and in view, as on the undersides
 * of tiles: their AO is about 0 throughout, which a black block holds for them all. The samples lie on a lattice over
 * each triangle, its corners and sides included, which a face it meets or open air brightens first; one is taken per
 * quarter radius along its longest side. Hidden samples, inside a solid by the share of rays meeting back faces past
 * `hidden`, keep a triangle charted, as part of it may yet show.
 */
export async function darkTriangles(
  receivers: BatchData[],
  open: Set<number>[],
  tracer: Tracer,
  radius: number,
  offset: number,
  hidden: number,
): Promise<Set<number>[]> {
  const points: number[] = [];
  // Per receiver and triangle, where its samples start among the points and how many it has.
  const samples: [number, number][][] = receivers.map(({ position: p, normal: n, index }, b) =>
    Array.from({ length: index.length / 3 }, (_, t): [number, number] => {
      if (open[b].has(t)) return [0, 0];
      const v = [index[3 * t], index[3 * t + 1], index[3 * t + 2]];
      const longest = Math.max(...[0, 1, 2].map((q) => Math.hypot(...[0, 1, 2].map((k) => p[3 * v[q] + k] - p[3 * v[(q + 1) % 3] + k]))));
      const steps = Math.min(MOST, Math.max(1, Math.ceil((longest / radius) * PER_RADIUS)));
      const first = points.length / 6;
      for (let i = 0; i <= steps; i++)
        for (let j = 0; i + j <= steps; j++) {
          const w = [i / steps, j / steps, (steps - i - j) / steps];
          const normal = [0, 1, 2].map((k) => w[0] * n[3 * v[0] + k] + w[1] * n[3 * v[1] + k] + w[2] * n[3 * v[2] + k]);
          const length = Math.hypot(...normal) || 1;
          for (let k = 0; k < 3; k++) points.push(w[0] * p[3 * v[0] + k] + w[1] * p[3 * v[1] + k] + w[2] * p[3 * v[2] + k] + (offset * normal[k]) / length);
          for (let k = 0; k < 3; k++) points.push(normal[k] / length);
        }
      return [first, points.length / 6 - first];
    }),
  );
  const traced = await tracer.trace(Float32Array.from(points), radius);
  return samples.map((triangles) => {
    const dark = new Set<number>();
    triangles.forEach(([first, count], t) => {
      if (!count) return;
      for (let s = first; s < first + count; s++) if (traced[2 * s] >= DARK || traced[2 * s + 1] >= hidden) return;
      dark.add(t);
    });
    return dark;
  });
}
