import type { BatchData } from "@drawcall/merge";
import type { Tracer } from "./trace/tracer.ts";

/** A value of each side of a surface: its front's, then its back's. */
export type Sides = [number, number];

/** AO below which a triangle's samples count as dark: what the map's bytes store as 0 to 3. */
const DARK = 4 / 255;
/** Samples per radius along a triangle's longest side. */
const PER_RADIUS = 4;

/**
 * Per receiver, its triangles of those `sampled` gives whose AO is even throughout on each side, with that AO: 1 for
 * those every sample traces open, no ray meeting anything within `radius`, such as most of a large ground, 0 for those
 * every sample traces dark and in view, as on the undersides of tiles, and NaN for those every sample traces inside a
 * solid, whose AO never shows. The samples lie on a lattice over each triangle, its corners and sides included, which a face
 * it meets or open air brightens first; one is taken per quarter radius along its longest side. A triangle partly
 * inside and partly dark is neither, as its visible part may not be dark throughout. Receivers `twoSided` gives are
 * traced from both sides.
 */
export async function evenTriangles(
  receivers: BatchData[],
  sampled: (batch: number, triangle: number) => boolean,
  twoSided: (batch: number) => boolean,
  tracer: Tracer,
  radius: number,
): Promise<Map<number, Sides>[]> {
  const points: number[] = [];
  const sides: boolean[] = [];
  // Per receiver and triangle, where its samples start among the points and how many it has.
  const samples: [number, number][][] = receivers.map(({ position: p, normal: n, index }, b) =>
    Array.from({ length: index.length / 3 }, (_, t): [number, number] => {
      if (!sampled(b, t)) return [0, 0];
      const v = [index[3 * t], index[3 * t + 1], index[3 * t + 2]];
      const longest = Math.max(...[0, 1, 2].map((q) => Math.hypot(...[0, 1, 2].map((k) => p[3 * v[q] + k] - p[3 * v[(q + 1) % 3] + k]))));
      const steps = Math.max(1, Math.ceil((longest / radius) * PER_RADIUS));
      const first = points.length / 6;
      for (let i = 0; i <= steps; i++)
        for (let j = 0; i + j <= steps; j++) {
          const w = [i / steps, j / steps, (steps - i - j) / steps];
          const normal = [0, 1, 2].map((k) => w[0] * n[3 * v[0] + k] + w[1] * n[3 * v[1] + k] + w[2] * n[3 * v[2] + k]);
          const length = Math.hypot(...normal) || 1;
          for (let k = 0; k < 3; k++) points.push(w[0] * p[3 * v[0] + k] + w[1] * p[3 * v[1] + k] + w[2] * p[3 * v[2] + k]);
          for (let k = 0; k < 3; k++) points.push(normal[k] / length);
          sides.push(twoSided(b));
        }
      return [first, points.length / 6 - first];
    }),
  );
  const traced = await tracer.trace(points, (point) => sides[point]);
  /** The AO side `side` of samples `first` to `first + count` takes throughout, if they agree on one. */
  const evenOn = (first: number, count: number, side: number) => {
    let [open, dark, inside] = [true, true, true];
    for (let s = first; s < first + count; s++) {
      const ao = traced[2 * s + side];
      open &&= ao === 1;
      dark &&= ao < DARK;
      inside &&= Number.isNaN(ao);
    }
    return inside ? NaN : open ? 1 : dark ? 0 : undefined;
  };
  return samples.map((triangles) => {
    const even = new Map<number, Sides>();
    triangles.forEach(([first, count], t) => {
      const [front, back] = [evenOn(first, count, 0), evenOn(first, count, 1)];
      if (count && front !== undefined && back !== undefined) even.set(t, [front, back]);
    });
    return even;
  });
}
