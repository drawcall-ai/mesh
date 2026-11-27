/** Triangles a leaf holds at most. */
const LEAF = 4;

/**
 * A bounding volume hierarchy over triangles, flattened depth first for the GPU: each node's left child follows it,
 * and its links hold its right child, or for a leaf its first triangle and their count.
 */
export interface BVH {
  /** Per node its box: min x, y, z, max x, y, z. */
  bounds: Float32Array<ArrayBuffer>;
  /** Per node: the right child and 0, or for a leaf its first triangle and their count. */
  links: Uint32Array<ArrayBuffer>;
  /** The triangles in leaf order, nine coordinates each. */
  triangles: Float32Array<ArrayBuffer>;
  /** Per triangle in leaf order, the triangle of the input it is. */
  order: Uint32Array;
}

/** A BVH over `triangles`, nine coordinates each, split at the median centroid along each node's widest axis. */
export function bvhOf(triangles: Float32Array): BVH {
  const count = triangles.length / 9;
  const centroids = new Float32Array(count * 3);
  for (let t = 0; t < count; t++)
    for (let k = 0; k < 3; k++) centroids[3 * t + k] = (triangles[9 * t + k] + triangles[9 * t + 3 + k] + triangles[9 * t + 6 + k]) / 3;
  const order = Uint32Array.from({ length: count }, (_, t) => t);
  const bounds: number[] = [],
    links: number[] = [];
  const build = (start: number, end: number): void => {
    const node = links.length / 2;
    const box = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
    const spread = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
    for (let i = start; i < end; i++) {
      const t = order[i];
      for (let k = 0; k < 3; k++) {
        for (let c = 0; c < 3; c++) {
          const v = triangles[9 * t + 3 * c + k];
          box[k] = Math.min(box[k], v);
          box[3 + k] = Math.max(box[3 + k], v);
        }
        spread[k] = Math.min(spread[k], centroids[3 * t + k]);
        spread[3 + k] = Math.max(spread[3 + k], centroids[3 * t + k]);
      }
    }
    bounds.push(...box);
    if (end - start <= LEAF) {
      links.push(start, end - start);
      return;
    }
    const widths = [0, 1, 2].map((k) => spread[3 + k] - spread[k]);
    const axis = widths.indexOf(Math.max(...widths));
    const sorted = Array.from(order.subarray(start, end)).sort((a, b) => centroids[3 * a + axis] - centroids[3 * b + axis]);
    order.set(sorted, start);
    const middle = (start + end) >> 1;
    links.push(0, 0);
    build(start, middle);
    links[2 * node] = links.length / 2;
    build(middle, end);
  };
  build(0, count);
  const ordered = new Float32Array(triangles.length);
  order.forEach((t, i) => ordered.set(triangles.subarray(9 * t, 9 * t + 9), 9 * i));
  return { bounds: Float32Array.from(bounds), links: Uint32Array.from(links), triangles: ordered, order };
}
