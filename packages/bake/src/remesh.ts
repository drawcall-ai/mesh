import { VERTEX_ARRAYS, type BatchData, type VertexArray } from "@drawcall/merge";

/**
 * Within what share of the AO radius `mend` takes vertices for one point, or for lying on an edge: a tenth of a
 * millimetre in metres.
 */
const MENDED = 1e-4;

/**
 * `batch` with the triangles `split` gives halved across all three sides, into four: two triangles sharing a side
 * share its middle, and the T-junctions left with triangles kept whole are for `mend` to split. New vertices
 * interpolate every array. `kept` gives each triangle the triangle of `batch` it is, or -1 for a quarter.
 */
export function halve(batch: BatchData, split: (triangle: number) => boolean): { batch: BatchData; kept: Int32Array } {
  const halved = new Remesher(batch).halve(split);
  return { batch: halved.batch, kept: Int32Array.from(halved.origins, (t, i) => (halved.whole[i] ? t : -1)) };
}

/**
 * `batch` with T-junctions split and triangles thinner than a share of `radius` left out, as `Remesher.mend` does, in
 * the scene's units, as the radius is.
 */
export function mend(batch: BatchData, radius: number): Pieces {
  return new Remesher(batch).mend(radius * MENDED);
}

/**
 * A batch remeshed, its vertices those it had and new ones after them, and per triangle the triangle of the batch it
 * came from.
 */
interface Pieces {
  batch: BatchData;
  origins: Uint32Array;
}

/** One batch as its triangles are halved or mended, on vertices it adds to as it goes. */
class Remesher {
  /** The batch's vertex arrays as they grow, those it has. */
  private readonly values: { position: number[]; normal: number[] } & Partial<Record<VertexArray, number[]>>;
  private readonly made = new Map<string, number>();
  private count: number;

  constructor(private readonly batch: BatchData) {
    const values = (array: ArrayLike<number> | null) => (array ? Array.from(array) : undefined);
    this.values = {
      position: Array.from(batch.position),
      normal: Array.from(batch.normal),
      tangent: values(batch.tangent),
      uv: values(batch.uv),
      color: values(batch.color),
      materialId: values(batch.materialId),
    };
    this.count = batch.position.length / 3;
  }

  /** The batch with the triangles `split` gives cut in four at the middles of their sides, and which are whole. */
  halve(split: (triangle: number) => boolean): Pieces & { whole: Uint8Array } {
    const { index } = this.batch;
    const out: number[] = [];
    const origins: number[] = [];
    const whole: number[] = [];
    const middle = (a: number, b: number) => {
      const key = `${Math.min(a, b)} ${Math.max(a, b)}`;
      let v = this.made.get(key);
      if (v === undefined) this.made.set(key, (v = this.between(Math.min(a, b), Math.max(a, b), 0.5)));
      return v;
    };
    for (let t = 0; t < index.length / 3; t++) {
      const [a, b, c] = [index[3 * t], index[3 * t + 1], index[3 * t + 2]];
      if (!split(t)) {
        out.push(a, b, c);
        origins.push(t);
        whole.push(1);
        continue;
      }
      const [ab, bc, ca] = [middle(a, b), middle(b, c), middle(c, a)];
      out.push(a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca);
      origins.push(t, t, t, t);
      whole.push(0, 0, 0, 0);
    }
    return { ...this.output(out, origins), whole: Uint8Array.from(whole) };
  }

  /**
   * The batch with every triangle that has another's vertex within `tolerance` of the inside of one of its edges split
   * there, toward the opposite corner, so that it shares that vertex's edges, and without triangles thinner than
   * `tolerance`, which draw next to nothing: the two sides of such a T-junction would otherwise not count as joined,
   * and unwrap into charts of their own.
   */
  mend(tolerance: number): Pieces {
    const { index } = this.batch;
    const p = this.values.position;
    // Distinct positions, by their first vertex, in cells about as wide as the batch's typical edge, so that a cell
    // holds a few of them however finely the batch is tessellated.
    const seen = new Set<string>();
    const grid = new PointGrid(Math.max(4 * tolerance, medianEdge(p, index)), tolerance);
    for (let v = 0; v < p.length / 3; v++) {
      const position = [0, 1, 2].map((k) => Math.round(p[3 * v + k] / tolerance)).join();
      if (seen.has(position)) continue;
      seen.add(position);
      grid.add(v, p[3 * v], p[3 * v + 1], p[3 * v + 2]);
    }
    // A position strictly inside the edge from a to b, with how far along it, if any.
    const inside = (a: number, b: number): { v: number; t: number } | null => {
      const [ax, ay, az] = [p[3 * a], p[3 * a + 1], p[3 * a + 2]];
      const [dx, dy, dz] = [p[3 * b] - ax, p[3 * b + 1] - ay, p[3 * b + 2] - az];
      const length = Math.hypot(dx, dy, dz);
      if (length < 2 * tolerance) return null;
      for (const v of grid.along([ax, ay, az], [dx, dy, dz])) {
        const [wx, wy, wz] = [p[3 * v] - ax, p[3 * v + 1] - ay, p[3 * v + 2] - az];
        const t = (wx * dx + wy * dy + wz * dz) / (length * length);
        if (t * length < tolerance || (1 - t) * length < tolerance) continue;
        if (Math.hypot(wx - t * dx, wy - t * dy, wz - t * dz) < tolerance) return { v, t };
      }
      return null;
    };
    const out: number[] = [];
    const origins: number[] = [];
    const split = (a: number, b: number, c: number, origin: number): void => {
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
        split(u, v, o, origin);
        split(v, w, o, origin);
        return;
      }
      out.push(a, b, c);
      origins.push(origin);
    };
    for (let t = 0; t < index.length; t += 3) split(index[t], index[t + 1], index[t + 2], t / 3);
    return this.output(out, origins);
  }

  /** The batch on the vertices made so far, drawing `index`, with the triangle each came from. */
  private output(index: number[], origins: number[]): Pieces {
    const { position, normal, tangent, uv, color, materialId } = this.values;
    const batch: BatchData = {
      ...this.batch,
      position: Float32Array.from(position),
      normal: Float32Array.from(normal),
      tangent: tangent ? Float32Array.from(tangent) : null,
      uv: uv ? Float32Array.from(uv) : null,
      color: color ? Uint8Array.from(color, Math.round) : null,
      materialId: materialId ? Uint16Array.from(materialId) : null,
      index: Uint32Array.from(index),
    };
    return { batch, origins: Uint32Array.from(origins) };
  }

  /** A new vertex `t` of the way from `a` to `b`, every array interpolated, the material ID `a`'s. */
  private between(a: number, b: number, t: number): number {
    for (const [name, size] of VERTEX_ARRAYS) {
      const values = this.values[name];
      if (values)
        for (let k = 0; k < size; k++)
          values.push(name === "materialId" ? values[size * a] : values[size * a + k] + t * (values[size * b + k] - values[size * a + k]));
    }
    return this.count++;
  }
}

/** The median length of the edges of the triangles `index` draws over positions `p`. */
function medianEdge(p: ArrayLike<number>, index: Uint32Array): number {
  const lengths = new Float64Array(index.length);
  for (let i = 0; i < index.length; i++) {
    const [a, b] = [index[i], index[i % 3 === 2 ? i - 2 : i + 1]];
    lengths[i] = Math.hypot(p[3 * b] - p[3 * a], p[3 * b + 1] - p[3 * a + 1], p[3 * b + 2] - p[3 * a + 2]);
  }
  return lengths.sort()[lengths.length >> 1] ?? 0;
}

/**
 * Points in a grid of cells `cell` wide, each in every cell its box `reach` wide meets, so that the cells a segment
 * passes through hold every point within `reach` of it. A cell's key hashes its indices, so that cells of any index
 * fit; cells sharing a key only add candidates, which callers test anyway.
 */
class PointGrid {
  private readonly cells = new Map<number, number[]>();

  constructor(
    private readonly cell: number,
    private readonly reach: number,
  ) {}

  add(point: number, x: number, y: number, z: number): void {
    const [lo, hi] = [-1, 1].map((side) => [x, y, z].map((v) => Math.floor((v + side * this.reach) / this.cell)));
    for (let i = lo[0]; i <= hi[0]; i++)
      for (let j = lo[1]; j <= hi[1]; j++)
        for (let k = lo[2]; k <= hi[2]; k++) {
          const key = this.key(i, j, k);
          const list = this.cells.get(key);
          if (list) list.push(point);
          else this.cells.set(key, [point]);
        }
  }

  /**
   * The points of the cells the segment from `from` along `d` passes through, walked cell by cell (Amanatides and Woo),
   * and maybe others, some more than once.
   */
  *along(from: number[], d: number[]): Generator<number> {
    const { cell } = this;
    const at = from.map((v) => Math.floor(v / cell));
    const end = from.map((v, k) => Math.floor((v + d[k]) / cell));
    const step = d.map(Math.sign);
    // How far along the segment, from 0 to 1, it next crosses a cell's side on each axis, and how far it goes per cell.
    const next = d.map((dk, k) => (dk ? ((at[k] + (dk > 0 ? 1 : 0)) * cell - from[k]) / dk : Infinity));
    const per = d.map((dk) => (dk ? cell / Math.abs(dk) : Infinity));
    for (;;) {
      yield* this.cells.get(this.key(at[0], at[1], at[2])) ?? [];
      const k = next[0] < next[1] ? (next[0] < next[2] ? 0 : 2) : next[1] < next[2] ? 1 : 2;
      if ((at[0] === end[0] && at[1] === end[1] && at[2] === end[2]) || next[k] > 1) return;
      at[k] += step[k];
      next[k] += per[k];
    }
  }

  private key(x: number, y: number, z: number): number {
    return Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791);
  }
}
