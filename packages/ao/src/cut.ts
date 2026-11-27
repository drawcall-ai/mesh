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

/**
 * Within what share of the AO radius `mend` takes vertices for one point, or for lying on an edge: a tenth of a
 * millimetre in metres.
 */
const MENDED = 1e-4;

/**
 * `batches` with every triangle longer than two cells cut into the cells of a grid `cell` wide, so that the parts of a
 * large surface far from everything can be told apart from the parts near something. Each edge is cut where it crosses
 * a grid plane, at a point computed from its two ends alone, so that two cut triangles sharing an edge share its
 * points; the triangles they leave T-junctions with are for `mend` to split. New vertices interpolate every array.
 */
export function cut(batches: BatchData[], cell: number): BatchData[] {
  // Smaller triangles take few texels whether or not they are open.
  const large = (p: Float32Array, a: number, b: number, c: number) =>
    [0, 1, 2].some((k) => Math.max(p[3 * a + k], p[3 * b + k], p[3 * c + k]) - Math.min(p[3 * a + k], p[3 * b + k], p[3 * c + k]) > 2 * cell);
  return batches.map((batch) => new Cutter(batch, cell).cut(large));
}

/**
 * `batches` with T-junctions split and triangles thinner than a share of `radius` left out, as `Cutter.mend` does, in
 * the scene's units, as the radius is.
 */
export function mend(batches: BatchData[], radius: number): BatchData[] {
  return batches.map((batch) => new Cutter(batch, radius).mend(radius * MENDED));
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

  cut(large: (p: Float32Array, a: number, b: number, c: number) => boolean): BatchData {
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
      else out.push(a, b, c);
    }
    return this.output(out);
  }

  /**
   * The batch with every triangle that has another's vertex within `tolerance` of the inside of one of its edges split
   * there, toward the opposite corner, so that it shares that vertex's edges, and without triangles thinner than
   * `tolerance`, which draw next to nothing: the two sides of such a T-junction would otherwise not count as joined,
   * and unwrap into charts of their own.
   */
  mend(tolerance: number): BatchData {
    const { index } = this.batch;
    const p = this.arrays[0].values;
    // Distinct positions in a grid of cells as wide as the Cutter's, by their first vertex. A cell's key hashes its
    // indices, so that cells of any index fit; cells sharing a key only add candidates, which are tested anyway.
    const cells = new Map<number, number[]>();
    const seen = new Set<string>();
    const key = (x: number, y: number, z: number) => Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791);
    const cellOf = (x: number, y: number, z: number) => key(Math.floor(x / this.cell), Math.floor(y / this.cell), Math.floor(z / this.cell));
    for (let v = 0; v < p.length / 3; v++) {
      const position = [0, 1, 2].map((k) => Math.round(p[3 * v + k] / tolerance)).join();
      if (seen.has(position)) continue;
      seen.add(position);
      const cell = cellOf(p[3 * v], p[3 * v + 1], p[3 * v + 2]);
      const list = cells.get(cell);
      if (list) list.push(v);
      else cells.set(cell, [v]);
    }
    // A position strictly inside the edge from a to b, with how far along it, if any.
    const inside = (a: number, b: number): { v: number; t: number } | null => {
      const [ax, ay, az] = [p[3 * a], p[3 * a + 1], p[3 * a + 2]];
      const [dx, dy, dz] = [p[3 * b] - ax, p[3 * b + 1] - ay, p[3 * b + 2] - az];
      const length = Math.hypot(dx, dy, dz);
      if (length < 2 * tolerance) return null;
      const cell = (from: number, to: number, side: -1 | 1) =>
        Math.floor(((side < 0 ? Math.min(from, to) : Math.max(from, to)) + side * tolerance) / this.cell);
      for (let x = cell(ax, ax + dx, -1); x <= cell(ax, ax + dx, 1); x++)
        for (let y = cell(ay, ay + dy, -1); y <= cell(ay, ay + dy, 1); y++)
          for (let z = cell(az, az + dz, -1); z <= cell(az, az + dz, 1); z++)
            for (const v of cells.get(key(x, y, z)) ?? []) {
              const [wx, wy, wz] = [p[3 * v] - ax, p[3 * v + 1] - ay, p[3 * v + 2] - az];
              const t = (wx * dx + wy * dy + wz * dz) / (length * length);
              if (t * length < tolerance || (1 - t) * length < tolerance) continue;
              if (Math.hypot(wx - t * dx, wy - t * dy, wz - t * dz) < tolerance) return { v, t };
            }
      return null;
    };
    const out: number[] = [];
    const split = (a: number, b: number, c: number): void => {
      const area = Math.hypot(
        ...[0, 1, 2].map((k) => {
          const [i, j] = [(k + 1) % 3, (k + 2) % 3];
          return (p[3 * b + i] - p[3 * a + i]) * (p[3 * c + j] - p[3 * a + j]) - (p[3 * b + j] - p[3 * a + j]) * (p[3 * c + i] - p[3 * a + i]);
        }),
      );
      // Twice the area over the longest side: the triangle's least height.
      const longest = Math.max(
        ...[
          [a, b],
          [b, c],
          [c, a],
        ].map(([u, w]) => Math.hypot(p[3 * w] - p[3 * u], p[3 * w + 1] - p[3 * u + 1], p[3 * w + 2] - p[3 * u + 2])),
      );
      if (area < tolerance * longest) return;
      for (const [u, w, o] of [
        [a, b, c],
        [b, c, a],
        [c, a, b],
      ]) {
        const hit = inside(u, w);
        if (!hit) continue;
        const v = this.between(u, w, hit.t);
        split(u, v, o);
        split(v, w, o);
        return;
      }
      out.push(a, b, c);
    };
    for (let t = 0; t < index.length; t += 3) split(index[t], index[t + 1], index[t + 2]);
    return this.output(out);
  }

  /** The batch on the vertices made so far, drawing `index`. */
  private output(index: number[]): BatchData {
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
      index: Uint32Array.from(index),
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
    v = this.between(a, b, (at - this.coordinate(a, axis)) / (this.coordinate(b, axis) - this.coordinate(a, axis)));
    this.made.set(key, v);
    return v;
  }

  /** A new vertex `t` of the way from `a` to `b`, every array interpolated, the material ID `a`'s. */
  private between(a: number, b: number, t: number): number {
    for (const { name, size, values } of this.arrays)
      for (let k = 0; k < size; k++)
        values.push(name === "materialId" ? values[size * a] : values[size * a + k] + t * (values[size * b + k] - values[size * a + k]));
    return this.count++;
  }

  private coordinate(v: number, axis: number): number {
    const position = this.arrays[0].values;
    return position[3 * v + axis];
  }
}
