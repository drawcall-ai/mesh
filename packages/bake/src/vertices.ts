import type { BatchData } from "@drawcall/merge";

/** Rings of hidden vertices around known ones that take the mean of their known neighbours, each an edge further. */
const REACH = 4;

/**
 * Per batch and channel, the value of each vertex that a triangle `traced` gives draws, NaN for the rest, alike on
 * every vertex of one position and normal, which models split on their uv seams: what `sample` gives that point and
 * normal, a side of batches `twoSided` gives, as AO's front and back, or a colour, then averaged with its neighbours
 * across the seams, which evens out the noise of rays pointing different ways. Vertices `sample` gives NaN, as inside a
 * solid, take the mean of their known neighbours instead, spreading a few edges, so that a model sunk into the ground
 * carries the AO of its visible part down to the ground; those no known neighbour reaches, wholly inside, are 1.
 */
export async function vertexValues(
  batches: BatchData[],
  traced: (batch: number, triangle: number) => boolean,
  twoSided: (batch: number) => boolean,
  sample: (points: number[], sides: boolean[]) => Promise<{ values: Float32Array; channels: number }>,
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
  const { values, channels } = await sample(points, sides);
  return graphs.map((graph, b) =>
    Array.from({ length: channels }, (_, channel) => {
      const ao = new Float32Array(slots[b].length).fill(NaN);
      const known = new Uint8Array(slots[b].length);
      slots[b].forEach((slot, w) => {
        if (slot < 0 || Number.isNaN(values[channels * slot + channel])) return;
        ao[w] = values[channels * slot + channel];
        known[w] = 1;
      });
      blend(ao, known, graph);
      reach(ao, known, graph);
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

/**
 * What vertex `v` of `batch` is the same vertex as others by, in any batch: its position to a hundred-thousandth of a
 * unit and its normal to a thousandth, which the copies a model splits on its uv seams agree to.
 */
export function weldKey({ position: p, normal: n }: BatchData, v: number): string {
  return [0, 1, 2].map((k) => `${Math.round(p[3 * v + k] * 1e5)} ${Math.round(n[3 * v + k] * 1e3)}`).join(" ");
}

function weldOf(batch: BatchData): Weld {
  const welds = new Map<string, number>();
  const first: number[] = [];
  const of = new Uint32Array(batch.position.length / 3);
  for (let v = 0; v < of.length; v++) {
    const key = weldKey(batch, v);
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

/** Each known vertex's value averaged with the mean of its known neighbours, weighted alike. */
function blend(ao: Float32Array, known: Uint8Array, graph: Graph): void {
  const smoothed = ao.slice();
  for (let v = 0; v < ao.length; v++) {
    const around = known[v] ? meanAround(ao, known, graph, v) : NaN;
    if (!Number.isNaN(around)) smoothed[v] = (ao[v] + around) / 2;
  }
  ao.set(smoothed);
}

/** `REACH` rings of unknown vertices around known ones given the mean of their known neighbours. */
function reach(ao: Float32Array, known: Uint8Array, graph: Graph): void {
  for (let pass = 0; pass < REACH; pass++) {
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
