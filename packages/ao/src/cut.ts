import { VERTEX_ARRAYS, type BatchData, type VertexArray } from "@drawcall/merge";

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
export function cut(batches: BatchData[], cell: number): Pieces[] {
  // Smaller triangles take few texels whether or not they are open.
  const large = (p: Float32Array, a: number, b: number, c: number) =>
    [0, 1, 2].some((k) => Math.max(p[3 * a + k], p[3 * b + k], p[3 * c + k]) - Math.min(p[3 * a + k], p[3 * b + k], p[3 * c + k]) > 2 * cell);
  return batches.map((batch) => new Remesher(batch).cut(large, cell));
}

/**
 * `pieces` with T-junctions split and triangles thinner than a share of `radius` left out, as `Remesher.mend` does, in
 * the scene's units, as the radius is; each piece still knows the triangle it came from.
 */
export function mend(pieces: Pieces[], radius: number): Pieces[] {
  return pieces.map(({ batch, origins }) => {
    const mended = new Remesher(batch).mend(radius * MENDED);
    return { batch: mended.batch, origins: mended.origins.map((t) => origins[t]) };
  });
}

/**
 * A batch remeshed, its vertices those it had and new ones after them, and per triangle the triangle of the batch it
 * came from.
 */
export interface Pieces {
  batch: BatchData;
  origins: Uint32Array;
}

/** A polygon's corner: a vertex, and the original edges of its triangle that it lies on. */
interface Corner {
  v: number;
  on: [number, number][];
}

/** The original edge that the side between corners `a` and `b` lies on, if any. */
const sideOf = (a: Corner, b: Corner): [number, number] | null =>
  a.on.find(([x, y]) => b.on.some(([u, w]) => (x === u && y === w) || (x === w && y === u))) ?? null;

/** One batch as its triangles are cut or mended, on vertices it adds to as it goes. */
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

  cut(large: (p: Float32Array, a: number, b: number, c: number) => boolean, cell: number): Pieces {
    const { index } = this.batch;
    const out: number[] = [];
    const origins: number[] = [];
    const fan = (polygon: Corner[], origin: number) => {
      for (let i = 1; i + 1 < polygon.length; i++) {
        out.push(polygon[0].v, polygon[i].v, polygon[i + 1].v);
        origins.push(origin);
      }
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
      if (large(this.batch.position, a, b, c)) for (const polygon of this.clip(triangle, cell)) fan(polygon, t / 3);
      else fan(triangle, t / 3);
    }
    return this.output(out, origins);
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

  /** `polygon` clipped into the cells of the grid, by the planes of x, then y, then z, each in ascending order. */
  private clip(polygon: Corner[], cell: number): Corner[][] {
    let polygons = [polygon];
    for (let axis = 0; axis < 3; axis++) {
      const next: Corner[][] = [];
      for (let piece of polygons) {
        const values = piece.map(({ v }) => this.coordinate(v, axis));
        for (let k = Math.floor(Math.min(...values) / cell) + 1; k * cell < Math.max(...values); k++) {
          const [below, above] = this.split(piece, axis, k * cell);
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
    for (const [name, size] of VERTEX_ARRAYS) {
      const values = this.values[name];
      if (values)
        for (let k = 0; k < size; k++)
          values.push(name === "materialId" ? values[size * a] : values[size * a + k] + t * (values[size * b + k] - values[size * a + k]));
    }
    return this.count++;
  }

  private coordinate(v: number, axis: number): number {
    return this.values.position[3 * v + axis];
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
