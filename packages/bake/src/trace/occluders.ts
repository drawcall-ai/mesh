import type { BatchData } from "@drawcall/merge";
import { DoubleSide } from "three/webgpu";

/**
 * Occluding triangles, nine coordinates each, and per triangle the share of rays meeting it that it stops, negative
 * for a double-sided triangle, whose back is a surface in view rather than the inside of a solid.
 */
export interface Occluders {
  triangles: Float32Array;
  coverage: Float32Array;
  /** Per triangle its diffuse colour, red, green and blue. */
  albedo: Float32Array;
  /** Per triangle the radiance it emits, red, green and blue. */
  emission: Float32Array;
}

/**
 * The triangles of `batches`, each with the share of its batch's `coverage`, or whole, and its material's `albedo`, by
 * the mean of its vertex colours, and `emission`, split in halves across their longest edge until none is longer than
 * `longest`: a BVH bounds long thin triangles, such as a wall's around its windows, so loosely that rays near them test
 * them all.
 */
export function occluders(batches: BatchData[], coverage: (Float32Array | null)[], albedo: number[][], emission: number[][], longest: number): Occluders {
  const out: number[] = [];
  const shares: number[] = [];
  const colours: number[] = [];
  const glows: number[] = [];
  const split = (t: number[], share: number, colour: number[], glow: number[]): void => {
    const length = (i: number, j: number) => Math.hypot(t[i] - t[j], t[i + 1] - t[j + 1], t[i + 2] - t[j + 2]);
    const lengths = [length(0, 3), length(3, 6), length(6, 0)];
    const max = Math.max(...lengths);
    if (max <= longest) {
      out.push(...t);
      shares.push(share);
      colours.push(...colour);
      glows.push(...glow);
      return;
    }
    const q = lengths.indexOf(max);
    const [i, j, k] = [3 * q, 3 * ((q + 1) % 3), 3 * ((q + 2) % 3)];
    const corner = (c: number) => t.slice(c, c + 3);
    const middle = [0, 1, 2].map((c) => (t[i + c] + t[j + c]) / 2);
    split([...corner(i), ...middle, ...corner(k)], share, colour, glow);
    split([...middle, ...corner(j), ...corner(k)], share, colour, glow);
  };
  batches.forEach(({ position, index, material, materialId, color }, b) => {
    const facing = "state" in material && material.state.side === DoubleSide ? -1 : 1;
    for (let t = 0; t < index.length; t += 3) {
      const corners = [index[t], index[t + 1], index[t + 2]];
      const id = materialId?.[corners[0]];
      const tint = (k: number) => (color ? corners.reduce((sum, v) => sum + color[4 * v + k], 0) / (3 * 255) : 1);
      split(
        corners.flatMap((v) => Array.from(position.subarray(3 * v, 3 * v + 3))),
        facing * (coverage[b]?.[t / 3] ?? 1),
        id === undefined ? [0, 0, 0] : albedo[id].map((v, k) => v * tint(k)),
        id === undefined ? [0, 0, 0] : emission[id],
      );
    }
  });
  return { triangles: Float32Array.from(out), coverage: Float32Array.from(shares), albedo: Float32Array.from(colours), emission: Float32Array.from(glows) };
}
