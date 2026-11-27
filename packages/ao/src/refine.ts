import { HIDDEN, type Surface, edgeKey } from "./surface.ts";
import type { Tracer } from "./trace/tracer.ts";

/** Rounds of refinement at most: each halves the edges of the triangles that AO still bends over. */
const ROUNDS = 12;
/** AO interpolated over a triangle may miss the traced AO by this much before the triangle splits. */
const TOLERANCE = 0.08;

/** A point of a triangle: its weights of the triangle's corners. */
type Weights = readonly [number, number, number];

/** Points on surfaces to trace together, each where it lies between up to three vertices of its surface. */
class Trace {
  private readonly points: { surface: Surface; corners: readonly [number, number, number]; weights: Weights }[] = [];

  /** Add a point, answering its index among those `run` traces. */
  add(surface: Surface, corners: readonly [number, number, number], weights: Weights): number {
    return this.points.push({ surface, corners, weights }) - 1;
  }

  get size(): number {
    return this.points.length;
  }

  /** Per point its AO and the share of its rays that meet a back face first, as `Tracer.trace` gives them. */
  async run(tracer: Tracer, offset: number): Promise<Float32Array> {
    const points = new Float32Array(this.points.length * 6);
    this.points.forEach(({ surface, corners: [a, b, c], weights }, i) => surface.samplePoint(a, b, c, weights, offset, points, i));
    return tracer.trace(points);
  }
}

/** An edge of a surface traced at points along it: from vertex `a` to `b`, the first of its points, and how many. */
interface EdgeTest {
  a: number;
  b: number;
  first: number;
  count: number;
}

/**
 * Refine `surfaces` until AO stored per vertex follows the traced AO, tracing each vertex. Each unsettled triangle is
 * traced at points a third of the radius apart, along its edges and over its area, and splits where AO interpolated
 * from its corners misses them, down to edges of a 32nd of the radius: contacts get dense triangles, open surfaces stay
 * as they were. Edges split alike wherever surfaces share them, by position, so refinement opens no cracks.
 */
export async function refine(surfaces: Surface[], tracer: Tracer, radius: number): Promise<void> {
  const offset = radius * 0.004,
    spacing = radius / 3,
    shortest = radius / 32;
  for (let round = 0; ; round++) {
    const trace = new Trace();
    // Vertices without AO, traced where they are.
    const vertices: [Surface, number, number][] = [];
    for (const surface of surfaces)
      for (let v = 0; v < surface.count; v++) if (Number.isNaN(surface.ao[v])) vertices.push([surface, v, trace.add(surface, [v, v, v], [1, 0, 0])]);
    // Unsettled triangles, traced along their edges, which triangles share, and over their area.
    const triangles: { surface: Surface; t: number; edges: EdgeTest[]; first: number; inside: Weights[] }[] = [];
    if (round < ROUNDS)
      for (const surface of surfaces) {
        const edges = new Map<number, EdgeTest>();
        const edgeOf = (a: number, b: number): EdgeTest => {
          let edge = edges.get(edgeKey(a, b));
          if (edge) return edge;
          const count = Math.max(2, Math.ceil(surface.length(a, b) / spacing)) - 1;
          edge = { a, b, first: trace.size, count };
          for (let k = 1; k <= count; k++) trace.add(surface, [a, b, b], [1 - k / (count + 1), k / (count + 1), 0]);
          edges.set(edgeKey(a, b), edge);
          return edge;
        };
        for (let t = 0; t < surface.settled.length; t++) {
          if (surface.settled[t]) continue;
          const [a, b, c] = surface.corners(t);
          const inside = insideOf(surface.area2(a, b, c) / 2, spacing);
          const first = trace.size;
          for (const w of inside) trace.add(surface, [a, b, c], w);
          triangles.push({ surface, t, edges: [edgeOf(a, b), edgeOf(b, c), edgeOf(c, a)], first, inside });
        }
      }
    if (!trace.size) return;
    const traced = await trace.run(tracer, offset);
    for (const [surface, v, i] of vertices) [surface.ao[v], surface.back[v]] = [traced[2 * i], traced[2 * i + 1]];
    for (const surface of surfaces) surface.dilate();
    if (!triangles.length) return;

    // Points inside solids, where most rays meet a back face first, are hidden: AO there need not be followed.
    const bends = (i: number, expected: number) => traced[2 * i + 1] < HIDDEN && Math.abs(traced[2 * i] - expected) > TOLERANCE;
    const edgeBends = ({ a, b, first, count }: EdgeTest, surface: Surface) => {
      for (let k = 1; k <= count; k++) if (bends(first + k - 1, surface.ao[a] + ((surface.ao[b] - surface.ao[a]) * k) / (count + 1))) return true;
      return false;
    };
    const split = new Set<number>();
    for (const { surface, t, edges, first, inside } of triangles) {
      const corners = surface.corners(t);
      const [ta, tb, tc] = corners.map((v) => surface.ao[v]);
      // An edge that AO bends along splits; a triangle that AO bends inside splits its longest edge.
      const keys = corners.map((v, q) => edgeKey(surface.points[v], surface.points[corners[(q + 1) % 3]]));
      const lengths = corners.map((v, q) => surface.length(v, corners[(q + 1) % 3]));
      const bent = edges.map((edge, q) => lengths[q] > shortest && edgeBends(edge, surface));
      if (!bent.some(Boolean) && inside.some((w, i) => bends(first + i, w[0] * ta + w[1] * tb + w[2] * tc))) {
        const longest = lengths.indexOf(Math.max(...lengths));
        bent[longest] = lengths[longest] > shortest;
      }
      surface.settled[t] = !bent.some(Boolean);
      keys.forEach((key, q) => bent[q] && split.add(key));
    }
    for (const surface of surfaces) surface.refine((key) => split.has(key));
  }
}

/** Where to trace inside a triangle of `area`: a point per `spacing`² in a stratified pattern, or its centre if it is smaller. */
function insideOf(area: number, spacing: number): Weights[] {
  const count = Math.floor(area / spacing ** 2);
  if (!count) return [[1 / 3, 1 / 3, 1 / 3]];
  return Array.from({ length: count }, (_, i): Weights => {
    // A point of the unit square, stratified along one axis and by the golden ratio along the other, folded onto the
    // triangle by the square root.
    const r = Math.sqrt((i + 0.5) / count),
      v = (i * 0.618034) % 1;
    return [1 - r, r * (1 - v), r * v];
  });
}
