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
      // Colours are stored normalized, and refined as the values they stand for.
      if (array) this.arrays[name] = Array.from(array, name === "color" ? (v: number) => v / 65535 : (v: number) => v);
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

  /** Which edge of triangle `t` is its longest: edge q runs from corner q to corner q + 1. */
  longest(t: number): number {
    const corners = this.corners(t);
    const lengths = corners.map((v, q) => this.length(v, corners[(q + 1) % 3]));
    return lengths.indexOf(Math.max(...lengths));
  }

  /** The key of edge `q` of triangle `t` by welded points. */
  edge(t: number, q: number): number {
    return edgeKey(this.points[this.index[3 * t + q]], this.points[this.index[3 * t + ((q + 1) % 3)]]);
  }

  /**
   * Bisect the triangles whose edges `split` picks by welded points, keeping winding and whether they are settled. A
   * triangle with a split edge must have its longest edge split too: it is halved from that edge's midpoint to the
   * opposite corner, and each half again from that midpoint, which keeps the angles of repeated splits bounded. New
   * vertices have no AO yet.
   */
  refine(split: (key: number) => boolean): void {
    const middles = new Map<number, number>();
    const middle = (a: number, b: number): number => {
      const key = edgeKey(a, b);
      let m = middles.get(key);
      if (m === undefined) middles.set(key, (m = this.addMiddle(a, b)));
      return m;
    };
    // Read before the index is rewritten.
    const triangles = this.index.length / 3;
    const longest = Array.from({ length: triangles }, (_, t) => this.longest(t));
    const splits = Array.from({ length: triangles }, (_, t) => [0, 1, 2].map((q) => split(this.edge(t, q))));
    const old = this.index.splice(0);
    const settled = this.settled.splice(0);
    for (let t = 0; t < triangles; t++) {
      const before = this.index.length;
      const turn = longest[t];
      // Turned so that the longest edge runs from a to b.
      const [a, b, c] = [0, 1, 2].map((q) => old[3 * t + ((q + turn) % 3)]);
      const [ab, bc, ca] = [0, 1, 2].map((q) => splits[t][(q + turn) % 3]);
      if (!ab) {
        if (bc || ca) throw new Error("@drawcall/mesh: a triangle split without its longest edge");
        this.index.push(a, b, c);
      } else {
        const m = middle(a, b);
        if (ca) this.index.push(a, m, middle(c, a), middle(c, a), m, c);
        else this.index.push(a, m, c);
        if (bc) this.index.push(m, b, middle(b, c), m, middle(b, c), c);
        else this.index.push(m, b, c);
      }
      for (let child = before; child < this.index.length; child += 3) this.settled.push(settled[t]);
    }
  }

  /**
   * Flip the diagonals of flat quads to the Delaunay one, which avoids thin triangles: two triangles of a piece flip
   * when they lie in one plane, their vertices' arrays are affine over both, so flipping draws them alike, and the
   * angles facing their shared edge add up past 180°. Done before AO is traced, so thin triangles, which bisection keeps
   * thin, do not carry AO far across flat faces.
   */
  flip(): void {
    const p = this.position;
    const triangles = new Map<number, number>();
    const directed = (a: number, b: number) => a * 2 ** 26 + b;
    const set = (t: number) => {
      for (let q = 0; q < 3; q++) triangles.set(directed(this.index[3 * t + q], this.index[3 * t + ((q + 1) % 3)]), t);
    };
    for (let t = 0; t < this.index.length / 3; t++) set(t);
    const sub = (a: number, b: number) => [0, 1, 2].map((k) => p[3 * a + k] - p[3 * b + k]);
    const cross = (u: number[], v: number[]) => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    const dot = (u: number[], v: number[]) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    const angle = (at: number, a: number, b: number) => {
      const [u, v] = [sub(a, at), sub(b, at)];
      return Math.atan2(Math.hypot(...cross(u, v)), dot(u, v));
    };
    const pending = Array.from({ length: this.index.length / 3 }, (_, t) =>
      [0, 1, 2].map((q) => [this.index[3 * t + q], this.index[3 * t + ((q + 1) % 3)]]),
    ).flat();
    for (let edge = pending.pop(); edge; edge = pending.pop()) {
      const [a, b] = edge;
      const t = triangles.get(directed(a, b)),
        u = triangles.get(directed(b, a));
      if (t === undefined || u === undefined || t === u) continue;
      const c = this.opposite(t, a, b),
        d = this.opposite(u, b, a);
      if (c === d || angle(c, a, b) + angle(d, b, a) <= Math.PI + 1e-9) continue;
      // The flipped triangles a, d, c and d, b, c must face as the pair did, which a convex quad gives.
      const normal = cross(sub(b, a), sub(c, a));
      const area = Math.hypot(...normal);
      if (dot(cross(sub(d, a), sub(c, a)), normal) <= 1e-9 * area || dot(cross(sub(b, d), sub(c, d)), normal) <= 1e-9 * area) continue;
      if (Math.abs(dot(sub(d, a), normal)) > 1e-6 * area || !this.affine(a, b, c, d)) continue;
      this.index.splice(3 * t, 3, a, d, c);
      this.index.splice(3 * u, 3, d, b, c);
      triangles.delete(directed(a, b));
      triangles.delete(directed(b, a));
      set(t);
      set(u);
      pending.push([a, d], [d, c], [c, a], [d, b], [b, c], [c, d]);
    }
  }

  /** The corner of triangle `t` that edge a, b does not touch. */
  private opposite(t: number, a: number, b: number): number {
    const corners = this.corners(t);
    const corner = corners.find((v) => v !== a && v !== b);
    if (corner === undefined) throw new Error("@drawcall/mesh: a degenerate triangle has no opposite corner");
    return corner;
  }

  /** Whether every array of vertex `d` is what triangle a, b, c gives it extended affinely over d's position. */
  private affine(a: number, b: number, c: number, d: number): boolean {
    const p = this.position;
    const sub = (x: number, y: number) => [0, 1, 2].map((k) => p[3 * x + k] - p[3 * y + k]);
    const [u, v, w] = [sub(b, a), sub(c, a), sub(d, a)];
    const dot = (x: number[], y: number[]) => x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
    // Barycentric weights of d in the plane of a, b, c.
    const [uu, uv, vv, wu, wv] = [dot(u, u), dot(u, v), dot(v, v), dot(w, u), dot(w, v)];
    const det = uu * vv - uv * uv;
    if (!(Math.abs(det) > 0)) return false;
    const s = (wu * vv - wv * uv) / det,
      t = (wv * uu - wu * uv) / det;
    for (const [name, size] of ARRAYS) {
      const values = this.arrays[name];
      if (!values || name === "position") continue;
      for (let k = 0; k < size; k++) {
        const at = (x: number) => values[size * x + k];
        const expected = at(a) + s * (at(b) - at(a)) + t * (at(c) - at(a));
        if (Math.abs(expected - at(d)) > 1e-4 * Math.max(1, Math.abs(at(d)))) return false;
      }
    }
    return true;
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

  /** The batch with its refined arrays and AO, of the vertices its triangles use. */
  build(): BatchData {
    const remap = new Int32Array(this.count).fill(-1);
    const used: number[] = [];
    const index = Uint32Array.from(this.index, (v) => {
      if (remap[v] < 0) remap[v] = used.push(v) - 1;
      return remap[v];
    });
    const gather = (name: ArrayName, size: number): number[] | null => {
      const values = this.arrays[name];
      return values ? used.flatMap((v) => values.slice(size * v, size * v + size)) : null;
    };
    const float = (name: ArrayName, size: number) => {
      const values = gather(name, size);
      return values ? new Float32Array(values) : null;
    };
    const color = gather("color", 4);
    const materialId = gather("materialId", 1);
    return {
      ...this.batch,
      position: new Float32Array(gather("position", 3) ?? []),
      normal: new Float32Array(gather("normal", 3) ?? []),
      tangent: float("tangent", 4),
      uv: float("uv", 2),
      color: color ? Uint16Array.from(color, (v) => Math.round(v * 65535)) : null,
      materialId: materialId ? new Uint16Array(materialId) : null,
      ao: Uint8Array.from(used, (v) => Math.round(Math.min(1, Math.max(0, this.ao[v])) * 255)),
      index,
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
