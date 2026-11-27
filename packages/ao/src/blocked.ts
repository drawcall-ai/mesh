import type { BatchData } from "@drawcall/merge";
import type { Tracer } from "./trace/tracer.ts";
import type { Block } from "./unwrap.ts";

/** AO below which a triangle's samples count as dark: what the map's bytes store as 0 to 3. */
const DARK = 4 / 255;
/** Samples per radius along a triangle's longest side, and at most along it. */
const [PER_RADIUS, MOST] = [4, 8];

/**
 * Per receiver, its triangles, of those `open` leaves, that need no texels of their own, by the block their AO is:
 * black where every sample traces dark, as on the undersides of tiles; white where every sample is hidden, its share
 * of rays meeting back faces past `hidden`, as on faces pressed into another. Hidden faces still show where they peek
 * out along their edges, as light as a fill from their neighbours would make them, not black. The samples lie on a
 * lattice over each triangle, drawn a little in from its sides, which a face it meets brightens; one is taken per
 * quarter radius along its longest side.
 */
export async function blockedTriangles(
  receivers: BatchData[],
  open: Set<number>[],
  tracer: Tracer,
  radius: number,
  offset: number,
  hidden: number,
): Promise<Map<number, Block>[]> {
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
          // Barycentric weights, drawn a tenth of the way in toward the centre.
          const w = [i / steps, j / steps, (steps - i - j) / steps].map((x) => 0.9 * x + 0.1 / 3);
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
    const blocked = new Map<number, Block>();
    triangles.forEach(([first, count], t) => {
      if (!count) return;
      let [dark, buried] = [true, true];
      for (let s = first; s < first + count; s++) {
        const hides = traced[2 * s + 1] >= hidden;
        buried &&= hides;
        dark &&= !hides && traced[2 * s] < DARK;
      }
      if (dark) blocked.set(t, "black");
      else if (buried) blocked.set(t, "white");
    });
    return blocked;
  });
}
