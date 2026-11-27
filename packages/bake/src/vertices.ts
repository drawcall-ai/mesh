import type { BatchData } from "@drawcall/merge";
import type { Tracer } from "./trace/tracer.ts";

/** Passes of filling hidden vertices from their neighbours, each reaching an edge further. */
const FILL = 4;

/**
 * Per batch and side, front then back, the AO of each vertex that a triangle `traced` gives draws, NaN for the rest,
 * alike on every vertex of one position and normal, which models split on their uv seams: traced once from that point
 * along its normal, from both sides for batches `twoSided` gives, then averaged with its neighbours across the seams,
 * which evens out the noise of rays pointing different ways. Vertices inside a solid take the mean of their visible
 * neighbours instead, spreading a few edges, so that a model sunk into the ground carries the AO of its visible part
 * down to the ground; those no visible neighbour reaches, wholly inside, are 1.
 */
export async function vertexAO(
  batches: BatchData[],
  traced: (batch: number, triangle: number) => boolean,
  twoSided: (batch: number) => boolean,
  tracer: Tracer,
): Promise<Float32Array[][]> {
  const welds = batches.map(weldOf);
  const graphs = batches.map((batch, b) => graphOf(batch, welds[b], (t) => traced(b, t)));
  const points: number[] = [];
  const sides: boolean[] = [];
  const slots = batches.map(({ position: p, normal: n }, b) =>
    welds[b].first.map((v, w) => {
      if (!degree(graphs[b], w)) return -1;
      const length = Math.hypot(n[3 * v], n[3 * v + 1], n[3 * v + 2]) || 1;
      points.push(p[3 * v], p[3 * v + 1], p[3 * v + 2], n[3 * v] / length, n[3 * v + 1] / length, n[3 * v + 2] / length);
      sides.push(twoSided(b));
      return points.length / 6 - 1;
    }),
  );
  const rays = await tracer.trace(points, (point) => sides[point]);
  return graphs.map((graph, b) =>
    [0, 1].map((side) => {
      const ao = new Float32Array(slots[b].length).fill(NaN);
      const known = new Uint8Array(slots[b].length);
      slots[b].forEach((slot, w) => {
        if (slot < 0 || Number.isNaN(rays[2 * slot + side])) return;
        ao[w] = rays[2 * slot + side];
        known[w] = 1;
      });
      smooth(ao, known, graph);
      fill(ao, known, graph);
      slots[b].forEach((slot, w) => {
        if (slot >= 0 && !known[w]) ao[w] = 1;
      });
      return Float32Array.from(welds[b].of, (w) => ao[w]);
    }),
  );
}

/** A batch's vertices welded where they share a position and normal: per vertex its weld, and per weld its first vertex. */
interface Weld {
  of: Uint32Array;
  first: Uint32Array;
}

function weldOf({ position: p, normal: n }: BatchData): Weld {
  const welds = new Map<string, number>();
  const first: number[] = [];
  const of = new Uint32Array(p.length / 3);
  for (let v = 0; v < of.length; v++) {
    // Positions to a hundred-thousandth of a unit and normals to a thousandth, which split copies agree to.
    const key = [0, 1, 2].map((k) => `${Math.round(p[3 * v + k] * 1e5)} ${Math.round(n[3 * v + k] * 1e3)}`).join(" ");
    let w = welds.get(key);
    if (w === undefined) {
      welds.set(key, (w = first.length));
      first.push(v);
    }
    of[v] = w;
  }
  return { of, first: Uint32Array.from(first) };
}

/**
 * Per weld, the other corners' welds of the triangles `traced` gives that it is a corner of, once per triangle:
 * `first[w]` to `first[w + 1]` in `corners`.
 */
interface Graph {
  first: Uint32Array;
  corners: Uint32Array;
}

function graphOf({ index: vertices }: BatchData, weld: Weld, traced: (triangle: number) => boolean): Graph {
  const index = Uint32Array.from(vertices, (v) => weld.of[v]);
  const first = new Uint32Array(weld.first.length + 1);
  const triangles: number[] = [];
  for (let t = 0; t < index.length / 3; t++) {
    if (!traced(t)) continue;
    triangles.push(t);
    for (let q = 0; q < 3; q++) first[index[3 * t + q] + 1] += 2;
  }
  for (let v = 1; v < first.length; v++) first[v] += first[v - 1];
  const corners = new Uint32Array(first[first.length - 1]);
  const filled = first.slice(0, -1);
  for (const t of triangles)
    for (let q = 0; q < 3; q++) {
      const v = index[3 * t + q];
      corners[filled[v]++] = index[3 * t + ((q + 1) % 3)];
      corners[filled[v]++] = index[3 * t + ((q + 2) % 3)];
    }
  return { first, corners };
}

const degree = ({ first }: Graph, v: number) => first[v + 1] - first[v];

/** The mean AO of `v`'s known neighbours, or NaN without any. */
function meanAround(ao: Float32Array, known: Uint8Array, { first, corners }: Graph, v: number): number {
  let [sum, count] = [0, 0];
  for (let i = first[v]; i < first[v + 1]; i++)
    if (known[corners[i]]) {
      sum += ao[corners[i]];
      count++;
    }
  return count ? sum / count : NaN;
}

/** Each known vertex's AO averaged with the mean of its known neighbours, weighted alike. */
function smooth(ao: Float32Array, known: Uint8Array, graph: Graph): void {
  const smoothed = ao.slice();
  for (let v = 0; v < ao.length; v++) {
    const around = known[v] ? meanAround(ao, known, graph, v) : NaN;
    if (!Number.isNaN(around)) smoothed[v] = (ao[v] + around) / 2;
  }
  ao.set(smoothed);
}

/** `FILL` rings of unknown vertices around known ones given the mean of their known neighbours. */
function fill(ao: Float32Array, known: Uint8Array, graph: Graph): void {
  for (let pass = 0; pass < FILL; pass++) {
    const filled: [number, number][] = [];
    for (let v = 0; v < ao.length; v++) {
      const around = known[v] || !degree(graph, v) ? NaN : meanAround(ao, known, graph, v);
      if (!Number.isNaN(around)) filled.push([v, around]);
    }
    if (!filled.length) return;
    for (const [v, value] of filled) {
      ao[v] = value;
      known[v] = 1;
    }
  }
}
