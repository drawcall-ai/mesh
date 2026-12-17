import type { BatchData } from "@drawcall/merge";

/**
 * Per triangle of each of `batches`, the surface it belongs to, numbered across the batches: triangles join a surface
 * where they share a corner's position, to a hundred-thousandth of a unit, as a mesh's triangles do across its seams.
 * What is smoothed in space smooths along a surface and never across the gap between two, such as the floors of two
 * rooms either side of the wall between them.
 */
export function surfacesOf(batches: BatchData[]): Uint32Array[] {
  let next = 0;
  return batches.map(({ position: p, index }) => {
    // Per vertex its first copy at its position, then per copy its root, joined over each triangle's corners.
    const copies = new Map<string, number>();
    const parent = Int32Array.from({ length: p.length / 3 }, (_, v) => {
      const key = `${Math.round(p[3 * v] * 1e5)} ${Math.round(p[3 * v + 1] * 1e5)} ${Math.round(p[3 * v + 2] * 1e5)}`;
      const first = copies.get(key);
      if (first !== undefined) return first;
      copies.set(key, v);
      return v;
    });
    const root = (v: number): number => {
      while (parent[v] !== v) v = parent[v] = parent[parent[v]];
      return v;
    };
    for (let i = 0; i < index.length; i += 3) {
      const a = root(index[i]);
      for (const v of [index[i + 1], index[i + 2]]) parent[root(v)] = a;
    }
    const numbers = new Map<number, number>();
    return Uint32Array.from({ length: index.length / 3 }, (_, t) => {
      const r = root(index[3 * t]);
      let n = numbers.get(r);
      if (n === undefined) numbers.set(r, (n = next++));
      return n;
    });
  });
}
