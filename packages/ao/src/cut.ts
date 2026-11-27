import type { BatchData } from "@drawcall/merge";

/** The vertex arrays of a batch that cutting interpolates, with their item sizes. */
const ARRAYS = [
  ["position", 3],
  ["normal", 3],
  ["tangent", 4],
  ["uv", 2],
  ["color", 4],
  ["materialId", 1],
] as const;

/** Positions closer than 1 / WELD of a unit on every axis are one point. */
const WELD = 1e5;

/**
 * `batches` with every triangle longer than two cells cut into the cells of a grid `cell` wide, so that the parts of a
 * large surface far from everything can be told apart from the parts near something. Each edge is cut where it crosses
 * a grid plane, at a point computed from its two ends alone, and the triangles of other batches and of smaller size
 * that share a cut edge are cut there too, as fans: the cut opens no cracks. New vertices interpolate every array.
 */
export function cut(batches: BatchData[], cell: number): BatchData[] {
  const weld = (p: Float32Array, v: number) => [0, 1, 2].map((k) => Math.round(p[3 * v + k] * WELD)).join();
  const edgeKey = (p: Float32Array, a: number, b: number) => [weld(p, a), weld(p, b)].sort().join("|");
  // Smaller triangles take few texels whether or not they are open.
  const large = (p: Float32Array, a: number, b: number, c: number) =>
    [0, 1, 2].some((k) => Math.max(p[3 * a + k], p[3 * b + k], p[3 * c + k]) - Math.min(p[3 * a + k], p[3 * b + k], p[3 * c + k]) > 2 * cell);
  // The edges of every large triangle, by their ends' positions, which smaller triangles sharing them cut too.
  const cutEdges = new Set<string>();
  for (const { position: p, index } of batches)
    for (let t = 0; t < index.length; t += 3)
      if (large(p, index[t], index[t + 1], index[t + 2])) for (let q = 0; q < 3; q++) cutEdges.add(edgeKey(p, index[t + q], index[t + ((q + 1) % 3)]));
  if (!cutEdges.size) return batches;
  return batches.map((batch) => new Cutter(batch, cell).cut(large, (a, b) => cutEdges.has(edgeKey(batch.position, a, b))));
}

/** A polygon's corner: a vertex, and the original edges of its triangle that it lies on. */
interface Corner {
  v: number;
  on: [number, number][];
}

/** The original edge that the side between corners `a` and `b` lies on, if any. */
const sideOf = (a: Corner, b: Corner): [number, number] | null =>
  a.on.find(([x, y]) => b.on.some(([u, w]) => (x === u && y === w) || (x === w && y === u))) ?? null;

/** One batch as its triangles are cut. */
class Cutter {
  private readonly arrays: { name: (typeof ARRAYS)[number][0]; size: number; values: number[] }[] = [];
  private readonly made = new Map<string, number>();
  private count: number;

  constructor(
    private readonly batch: BatchData,
    private readonly cell: number,
  ) {
    for (const [name, size] of ARRAYS) {
      const array = batch[name];
      if (array) this.arrays.push({ name, size, values: Array.from(array) });
    }
    this.count = batch.position.length / 3;
  }

  cut(large: (p: Float32Array, a: number, b: number, c: number) => boolean, shared: (a: number, b: number) => boolean): BatchData {
    const { index } = this.batch;
    const out: number[] = [];
    const fan = (polygon: Corner[]) => {
      for (let i = 1; i + 1 < polygon.length; i++) out.push(polygon[0].v, polygon[i].v, polygon[i + 1].v);
    };
    for (let t = 0; t < index.length; t += 3) {
      const [a, b, c] = [index[t], index[t + 1], index[t + 2]];
      const triangle: Corner[] = [
        {
          v: a,
          on: [
            [c, a],
            [a, b],
          ],
        },
        {
          v: b,
          on: [
            [a, b],
            [b, c],
          ],
        },
        {
          v: c,
          on: [
            [b, c],
            [c, a],
          ],
        },
      ];
      if (large(this.batch.position, a, b, c)) for (const polygon of this.clip(triangle)) fan(polygon);
      else if ([0, 1, 2].some((q) => shared(index[t + q], index[t + ((q + 1) % 3)]))) fan(this.withCrossings(triangle, shared));
      else out.push(a, b, c);
    }
    const typed = <T extends Float32Array | Uint16Array | Uint8Array>(name: (typeof ARRAYS)[number][0], make: (values: number[]) => T): T | null => {
      const array = this.arrays.find((entry) => entry.name === name);
      return array ? make(array.values) : null;
    };
    const floats = (values: number[]) => Float32Array.from(values);
    return {
      ...this.batch,
      position: typed("position", floats) ?? new Float32Array(0),
      normal: typed("normal", floats) ?? new Float32Array(0),
      tangent: typed("tangent", floats),
      uv: typed("uv", floats),
      color: typed("color", (values) => Uint8Array.from(values, Math.round)),
      materialId: typed("materialId", (values) => Uint16Array.from(values)),
      index: Uint32Array.from(out),
    };
  }

  /** `polygon` clipped into the cells of the grid, by the planes of x, then y, then z, each in ascending order. */
  private clip(polygon: Corner[]): Corner[][] {
    let polygons = [polygon];
    for (let axis = 0; axis < 3; axis++) {
      const next: Corner[][] = [];
      for (let piece of polygons) {
        const values = piece.map(({ v }) => this.coordinate(v, axis));
        for (let k = Math.floor(Math.min(...values) / this.cell) + 1; k * this.cell < Math.max(...values); k++) {
          const [below, above] = this.split(piece, axis, k * this.cell);
          if (below.length >= 3) next.push(below);
          piece = above;
        }
        if (piece.length >= 3) next.push(piece);
      }
      polygons = next;
    }
    return polygons;
  }

  /** `polygon` split by the plane where coordinate `axis` is `at`: its part below and its part above. */
  private split(polygon: Corner[], axis: number, at: number): [Corner[], Corner[]] {
    const below: Corner[] = [],
      above: Corner[] = [];
    polygon.forEach((corner, i) => {
      const next = polygon[(i + 1) % polygon.length];
      const [here, there] = [this.coordinate(corner.v, axis) - at, this.coordinate(next.v, axis) - at];
      if (here <= 0) below.push(corner);
      if (here >= 0) above.push(corner);
      if ((here < 0 && there > 0) || (here > 0 && there < 0)) {
        const side = sideOf(corner, next);
        const crossing = { v: this.crossing(corner, next, axis, at), on: side ? [side] : [] };
        below.push(crossing);
        above.push(crossing);
      }
    });
    return [below, above];
  }

  /** `triangle` with a corner at every point where a shared side crosses a grid plane, in order along the side. */
  private withCrossings(triangle: Corner[], shared: (a: number, b: number) => boolean): Corner[] {
    return triangle.flatMap((corner, i) => {
      const next = triangle[(i + 1) % 3];
      if (!shared(corner.v, next.v)) return [corner];
      const crossings: { t: number; v: number }[] = [];
      for (let axis = 0; axis < 3; axis++) {
        const [from, to] = [this.coordinate(corner.v, axis), this.coordinate(next.v, axis)];
        for (let k = Math.floor(Math.min(from, to) / this.cell) + 1; k * this.cell < Math.max(from, to); k++)
          crossings.push({ t: (k * this.cell - from) / (to - from), v: this.crossing(corner, next, axis, k * this.cell) });
      }
      crossings.sort((x, y) => x.t - y.t);
      const side = sideOf(corner, next);
      return [corner, ...crossings.map(({ v }) => ({ v, on: side ? [side] : [] }))];
    });
  }

  /**
   * The vertex where the side from `from` to `to` crosses the plane of coordinate `axis` at `at`. On an original edge
   * it is computed from that edge's two ends, ordered by position, so that every triangle sharing the edge gets the
   * same point; inside a triangle, from the side's ends.
   */
  private crossing(from: Corner, to: Corner, axis: number, at: number): number {
    const ends: [number, number] = sideOf(from, to) ?? [from.v, to.v];
    const c = (v: number, k: number) => this.coordinate(v, k);
    const [a, b] = [...ends].sort((x, y) => c(x, 0) - c(y, 0) || c(x, 1) - c(y, 1) || c(x, 2) - c(y, 2) || x - y);
    const key = `${a} ${b} ${axis} ${at}`;
    let v = this.made.get(key);
    if (v !== undefined) return v;
    const t = (at - this.coordinate(a, axis)) / (this.coordinate(b, axis) - this.coordinate(a, axis));
    v = this.count++;
    for (const { name, size, values } of this.arrays)
      for (let k = 0; k < size; k++)
        values.push(name === "materialId" ? values[size * a] : values[size * a + k] + t * (values[size * b + k] - values[size * a + k]));
    this.made.set(key, v);
    return v;
  }

  private coordinate(v: number, axis: number): number {
    const position = this.arrays[0].values;
    return position[3 * v + axis];
  }
}
