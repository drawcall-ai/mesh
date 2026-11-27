import type { BatchData } from "@drawcall/merge";

/** The vertex arrays of a batch that refinement interpolates, with their item sizes. */
const ARRAYS = [
  ["position", 3],
  ["normal", 3],
  ["tangent", 4],
  ["uv", 2],
  ["color", 4],
  ["materialId", 1],
] as const;
type ArrayName = (typeof ARRAYS)[number][0];

/** The share of a point's rays meeting a back face first past which it lies inside a solid, hidden. */
export const HIDDEN = 0.5;

/** Positions closer than 1 / WELD of a unit on every axis are one point. */
const WELD = 1e5;

/** Points of every surface welded by position, so that surfaces meeting at an edge split it alike. */
export class Welder {
  private readonly ids = new Map<string, number>();

  id(x: number, y: number, z: number): number {
    const key = `${Math.round(x * WELD)},${Math.round(y * WELD)},${Math.round(z * WELD)}`;
    let id = this.ids.get(key);
    if (id === undefined) this.ids.set(key, (id = this.ids.size));
    return id;
  }
}

/** The key of the edge between welded points `a` and `b`, either way round. */
export const edgeKey = (a: number, b: number): number => (a < b ? a * 2 ** 26 + b : b * 2 ** 26 + a);

/**
 * A table batch's triangles as refinement splits them: each split edge gets a vertex at its midpoint, with every
 * array interpolated halfway, so the batch draws as it did; only AO, per vertex, tells the new vertices apart.
 */
export class Surface {
  readonly arrays: Partial<Record<ArrayName, number[]>> = {};
  readonly index: number[];
  /** Each vertex's welded point. */
  readonly points: number[] = [];
  /** Each vertex's AO, NaN until traced. */
  readonly ao: number[] = [];
  /** Each vertex's share of rays that met a back face first, NaN until traced: past a half, it lies inside a solid. */
  readonly back: number[] = [];
  /** Per triangle whether AO interpolated over it follows the traced AO, or it is too small to split. */
  readonly settled: boolean[];

  constructor(
    readonly batch: BatchData,
    private readonly welder: Welder,
  ) {
    for (const [name] of ARRAYS) {
      const array = batch[name];
      if (array) this.arrays[name] = Array.from(array);
    }
    this.index = Array.from(batch.index);
    this.settled = new Array<boolean>(this.index.length / 3).fill(false);
    for (let v = 0; v < batch.position.length / 3; v++) this.addPoint(v);
  }

  get count(): number {
    return this.points.length;
  }

  /** The vertices of triangle `t`. */
  corners(t: number): [number, number, number] {
    return [this.index[3 * t], this.index[3 * t + 1], this.index[3 * t + 2]];
  }

  length(a: number, b: number): number {
    const p = this.position;
    return Math.hypot(p[3 * a] - p[3 * b], p[3 * a + 1] - p[3 * b + 1], p[3 * a + 2] - p[3 * b + 2]);
  }

  /** Twice the area of triangle `a`, `b`, `c`. */
  area2(a: number, b: number, c: number): number {
    const p = this.position;
    const [ux, uy, uz] = [0, 1, 2].map((k) => p[3 * b + k] - p[3 * a + k]);
    const [vx, vy, vz] = [0, 1, 2].map((k) => p[3 * c + k] - p[3 * a + k]);
    return Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
  }

  /**
   * Write where to sample AO at the point of weights `w` of vertices `a`, `b` and `c` into `out` at point `at`: x, y, z,
   * then the interpolated normal, of unit length, and the point `offset` off the surface along it.
   */
  samplePoint(a: number, b: number, c: number, w: readonly [number, number, number], offset: number, out: Float32Array, at: number): void {
    const p = this.position,
      n = this.normal,
      o = 6 * at;
    const at3 = (array: number[], k: number) => w[0] * array[3 * a + k] + w[1] * array[3 * b + k] + w[2] * array[3 * c + k];
    const [nx, ny, nz] = [0, 1, 2].map((k) => at3(n, k));
    const l = Math.hypot(nx, ny, nz) || 1;
    out[o + 3] = nx / l;
    out[o + 4] = ny / l;
    out[o + 5] = nz / l;
    for (let k = 0; k < 3; k++) out[o + k] = at3(p, k) + offset * out[o + 3 + k];
  }

  /**
   * Split the edges that `split` picks by welded points: one edge of a triangle splits it in two, two in three, all
   * three in four, keeping its winding and whether it is settled. New vertices have no AO yet.
   */
  refine(split: (key: number) => boolean): void {
    const middles = new Map<number, number>();
    const middle = (a: number, b: number): number => {
      const key = edgeKey(a, b);
      let m = middles.get(key);
      if (m === undefined) middles.set(key, (m = this.addMiddle(a, b)));
      return m;
    };
    const old = this.index.splice(0);
    const settled = this.settled.splice(0);
    for (let t = 0; t < old.length; t += 3) {
      const before = this.index.length;
      const corners = [old[t], old[t + 1], old[t + 2]];
      const splits = corners.map((a, q) => split(edgeKey(this.points[a], this.points[corners[(q + 1) % 3]])));
      const count = splits.filter(Boolean).length;
      // Turned so that the split edges come first: edge q runs from corner q to corner q + 1.
      const turn = count === 1 ? splits.indexOf(true) : count === 2 ? splits.indexOf(false) + 1 : 0;
      const [a, b, c] = [0, 1, 2].map((q) => corners[(q + turn) % 3]);
      if (count === 0) this.index.push(a, b, c);
      else if (count === 1) {
        const m = middle(a, b);
        this.index.push(a, m, c, m, b, c);
      } else if (count === 2) {
        const [ab, bc] = [middle(a, b), middle(b, c)];
        this.index.push(ab, b, bc);
        // The quad left over, cut along its shorter diagonal.
        if (this.length(a, bc) < this.length(ab, c)) this.index.push(a, ab, bc, a, bc, c);
        else this.index.push(a, ab, c, ab, bc, c);
      } else {
        const [ab, bc, ca] = [middle(a, b), middle(b, c), middle(c, a)];
        this.index.push(a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca);
      }
      for (let child = before; child < this.index.length; child += 3) this.settled.push(settled[t / 3]);
    }
  }

  /**
   * Give each hidden vertex, one inside a solid, the mean AO of its visible neighbours, spreading outward over hidden
   * ones: its own AO, traced from inside, would darken the visible surface it shares triangles with.
   */
  dilate(): void {
    const neighbours = Array.from({ length: this.count }, (): number[] => []);
    for (let t = 0; t < this.index.length; t += 3)
      for (let q = 0; q < 3; q++) neighbours[this.index[t + q]].push(this.index[t + ((q + 1) % 3)], this.index[t + ((q + 2) % 3)]);
    const known = this.back.map((back) => back < HIDDEN);
    for (let pass = 0, changed = true; changed && pass < 8; pass++) {
      changed = false;
      const filled: [number, number][] = [];
      for (let v = 0; v < this.count; v++) {
        if (known[v]) continue;
        const visible = neighbours[v].filter((n) => known[n]);
        if (visible.length) filled.push([v, visible.reduce((sum, n) => sum + this.ao[n], 0) / visible.length]);
      }
      for (const [v, ao] of filled) {
        this.ao[v] = ao;
        known[v] = changed = true;
      }
    }
  }

  /** The batch with its refined arrays and AO. */
  build(): BatchData {
    const float = (name: ArrayName) => {
      const values = this.arrays[name];
      return values ? new Float32Array(values) : null;
    };
    const materialId = this.arrays.materialId;
    return {
      ...this.batch,
      position: new Float32Array(this.position),
      normal: new Float32Array(this.normal),
      tangent: float("tangent"),
      uv: float("uv"),
      color: float("color"),
      materialId: materialId ? new Uint16Array(materialId) : null,
      ao: new Float32Array(this.ao),
      index: new Uint32Array(this.index),
    };
  }

  private get position(): number[] {
    const position = this.arrays.position;
    if (!position) throw new Error("@drawcall/mesh: a batch has no positions");
    return position;
  }

  private get normal(): number[] {
    const normal = this.arrays.normal;
    if (!normal) throw new Error("@drawcall/mesh: a batch has no normals");
    return normal;
  }

  private addPoint(v: number): void {
    const p = this.position;
    this.points.push(this.welder.id(p[3 * v], p[3 * v + 1], p[3 * v + 2]));
    this.ao.push(NaN);
    this.back.push(NaN);
  }

  /**
   * A vertex halfway between `a` and `b`. Normals and tangents are averaged without normalizing, as the GPU
   * interpolates them; a material ID is the same at both ends of an edge of the batch.
   */
  private addMiddle(a: number, b: number): number {
    const v = this.count;
    for (const [name, size] of ARRAYS) {
      const values = this.arrays[name];
      if (!values) continue;
      for (let k = 0; k < size; k++) values.push(name === "materialId" ? values[size * a] : (values[size * a + k] + values[size * b + k]) / 2);
    }
    this.addPoint(v);
    return v;
  }
}
