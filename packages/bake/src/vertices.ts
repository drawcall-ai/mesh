import type { BatchData } from "@drawcall/merge";
import { surfacesOf } from "./surfaces.ts";

/** Rings of hidden vertices around known ones that take the mean of their known neighbours, each an edge further. */
const REACH = 4;

/**
 * Per batch with triangles `valued` gives, `channels` values per vertex of its front, and of its back where `twoSided`
 * gives, -1 for the vertices of other triangles: alike on every vertex of one position, normal and side across the
 * batches, as models split them on their uv seams, what `sample` gives that point and normal, as x, y, z, nx, ny, nz
 * each, or turned around for a back, on its surface (see `surfacesOf`), then averaged with its neighbours, which evens
 * out the noise of rays pointing different ways. Vertices `sample` gives NaN, as inside a solid, take the mean of their known neighbours instead,
 * spreading a few edges, so that a model sunk into the ground carries the values of its visible part down to the
 * ground; those no known neighbour reaches, wholly inside, are 1.
 */
export async function vertexValues(
  batches: BatchData[],
  valued: Uint8Array[],
  twoSided: boolean[],
  channels: number,
  sample: (points: Float32Array, surfaces: Uint32Array) => Promise<Float32Array>,
): Promise<{ front: Float32Array | null; back: Float32Array | null }[]> {
  const { of, first } = weldOf(batches, valued);
  const graph = graphOf(batches, valued, of, first.length);
  const surface = new Uint32Array(first.length);
  surfacesOf(batches).forEach((surfaces, b) => {
    const { index } = batches[b];
    for (let t = 0; t < index.length / 3; t++) {
      if (!valued[b][t]) continue;
      for (let c = 0; c < 3; c++) surface[of[b][index[3 * t + c]]] = surfaces[t];
    }
  });
  // Per side, a point per weld, the back's for the welds of a double-sided batch.
  const backed = new Uint8Array(first.length);
  batches.forEach((_, b) => twoSided[b] && of[b].forEach((w) => w >= 0 && (backed[w] = 1)));
  const sides = [0, 1].map((side) => {
    const points: number[] = [];
    const surfaces: number[] = [];
    const slots = Array.from(first, ([b, v], w) => {
      if (side && !backed[w]) return -1;
      surfaces.push(surface[w]);
      const { position: p, normal: n } = batches[b];
      const length = (side ? -1 : 1) * (Math.hypot(n[3 * v], n[3 * v + 1], n[3 * v + 2]) || 1);
      points.push(p[3 * v], p[3 * v + 1], p[3 * v + 2], n[3 * v] / length, n[3 * v + 1] / length, n[3 * v + 2] / length);
      return points.length / 6 - 1;
    });
    return { points, surfaces, slots };
  });
  const values = await sample(Float32Array.from([...sides[0].points, ...sides[1].points]), Uint32Array.from([...sides[0].surfaces, ...sides[1].surfaces]));
  const [front, back] = sides.map(({ slots }, side) => {
    const offset = side ? sides[0].points.length / 6 : 0;
    const out = new Float32Array(first.length * channels);
    for (let c = 0; c < channels; c++) {
      const value = new Float32Array(first.length).fill(NaN);
      const known = new Uint8Array(first.length);
      slots.forEach((slot, w) => {
        const v = slot < 0 ? NaN : values[channels * (offset + slot) + c];
        if (Number.isNaN(v)) return;
        value[w] = v;
        known[w] = 1;
      });
      blend(value, known, graph);
      reach(value, known, graph);
      value.forEach((v, w) => (out[channels * w + c] = known[w] ? v : 1));
    }
    return out;
  });
  const gather = (welded: Float32Array, b: number) => {
    if (!valued[b].includes(1)) return null;
    return Float32Array.from({ length: of[b].length * channels }, (_, i) => {
      const w = of[b][Math.floor(i / channels)];
      return w < 0 ? -1 : welded[channels * w + (i % channels)];
    });
  };
  return batches.map((_, b) => ({ front: gather(front, b), back: twoSided[b] ? gather(back, b) : null }));
}

/**
 * The vertices of the batches' triangles `valued` gives welded where they share a position and normal: per batch and
 * vertex its weld, or -1, and per weld its first batch and vertex. A position counts to a hundred-thousandth of a unit
 * and a normal to a thousandth, which the copies a model splits on its uv seams agree to.
 */
function weldOf(batches: BatchData[], valued: Uint8Array[]): { of: Int32Array[]; first: [number, number][] } {
  const welds = new Map<string, number>();
  const first: [number, number][] = [];
  const of = batches.map(({ position: p, normal: n, index }, b) => {
    const weld = new Int32Array(p.length / 3).fill(-1);
    index.forEach((v, i) => {
      if (!valued[b][Math.floor(i / 3)] || weld[v] >= 0) return;
      const key = [0, 1, 2].map((k) => `${Math.round(p[3 * v + k] * 1e5)} ${Math.round(n[3 * v + k] * 1e3)}`).join(" ");
      let w = welds.get(key);
      if (w === undefined) welds.set(key, (w = first.push([b, v]) - 1));
      weld[v] = w;
    });
    return weld;
  });
  return { of, first };
}

/**
 * Per weld, the other corners' welds of the valued triangles it is a corner of, once per triangle: `first[w]` to
 * `first[w + 1]` in `corners`.
 */
interface Graph {
  first: Uint32Array;
  corners: Uint32Array;
}

function graphOf(batches: BatchData[], valued: Uint8Array[], of: Int32Array[], welds: number): Graph {
  const first = new Uint32Array(welds + 1);
  for (const [b, { index }] of batches.entries()) index.forEach((v, i) => valued[b][Math.floor(i / 3)] && (first[of[b][v] + 1] += 2));
  for (let w = 1; w < first.length; w++) first[w] += first[w - 1];
  const corners = new Uint32Array(first[welds]);
  const filled = first.slice(0, -1);
  for (const [b, { index }] of batches.entries())
    for (let i = 0; i < index.length; i++) {
      if (!valued[b][Math.floor(i / 3)]) continue;
      const t = i - (i % 3);
      const w = of[b][index[i]];
      corners[filled[w]++] = of[b][index[t + ((i + 1) % 3)]];
      corners[filled[w]++] = of[b][index[t + ((i + 2) % 3)]];
    }
  return { first, corners };
}

/** The mean value of `w`'s known neighbours, or NaN without any. */
function meanAround(value: Float32Array, known: Uint8Array, { first, corners }: Graph, w: number): number {
  let [sum, count] = [0, 0];
  for (let i = first[w]; i < first[w + 1]; i++)
    if (known[corners[i]]) {
      sum += value[corners[i]];
      count++;
    }
  return count ? sum / count : NaN;
}

/** Each known weld's value averaged with the mean of its known neighbours, weighted alike. */
function blend(value: Float32Array, known: Uint8Array, graph: Graph): void {
  const smoothed = value.slice();
  for (let w = 0; w < value.length; w++) {
    const around = known[w] ? meanAround(value, known, graph, w) : NaN;
    if (!Number.isNaN(around)) smoothed[w] = (value[w] + around) / 2;
  }
  value.set(smoothed);
}

/** `REACH` rings of unknown welds around known ones given the mean of their known neighbours. */
function reach(value: Float32Array, known: Uint8Array, graph: Graph): void {
  for (let pass = 0; pass < REACH; pass++) {
    const filled: [number, number][] = [];
    for (let w = 0; w < value.length; w++) {
      const around = known[w] ? NaN : meanAround(value, known, graph, w);
      if (!Number.isNaN(around)) filled.push([w, around]);
    }
    if (!filled.length) return;
    for (const [w, around] of filled) {
      value[w] = around;
      known[w] = 1;
    }
  }
}
