import type { BatchData } from "@drawcall/merge";

/**
 * The triangles of `batches`, nine coordinates each, split in halves across their longest edge until none is longer
 * than `longest`: a BVH bounds long thin triangles, such as a wall's around its windows, so loosely that rays near
 * them test them all.
 */
export function occluders(batches: BatchData[], longest: number): Float32Array {
  const out: number[] = [];
  const split = (t: number[]): void => {
    const length = (i: number, j: number) => Math.hypot(t[i] - t[j], t[i + 1] - t[j + 1], t[i + 2] - t[j + 2]);
    const lengths = [length(0, 3), length(3, 6), length(6, 0)];
    const max = Math.max(...lengths);
    if (max <= longest) {
      out.push(...t);
      return;
    }
    const q = lengths.indexOf(max);
    const [i, j, k] = [3 * q, 3 * ((q + 1) % 3), 3 * ((q + 2) % 3)];
    const corner = (c: number) => t.slice(c, c + 3);
    const middle = [0, 1, 2].map((c) => (t[i + c] + t[j + c]) / 2);
    split([...corner(i), ...middle, ...corner(k)]);
    split([...middle, ...corner(j), ...corner(k)]);
  };
  for (const { position, index } of batches)
    for (let t = 0; t < index.length; t += 3) split([index[t], index[t + 1], index[t + 2]].flatMap((v) => Array.from(position.subarray(3 * v, 3 * v + 3))));
  return Float32Array.from(out);
}
