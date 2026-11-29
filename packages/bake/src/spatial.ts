/** Grid cells a side at most, whose corners, of six axis sides each, a key numbers exactly, below 2^53. */
const CELLS = 1 << 16;

/**
 * `channels`, values per point of `points` (x, y, z, nx, ny, nz each), smoothed in space across about `cell` along
 * surfaces and `depth` across them: each splatted into the corners of the grid cell it lies in, by trilinear weights
 * and, apart per axis and side, by the squares of its normal's components, then read back from them alike, the cells of
 * each axis's sides `depth` deep along that axis. Light that varies slowly smooths so across charts, which a blur within
 * each chart cannot, where a surface is cut into many small ones, such as a curtain's folds or a wall around its
 * windows; the two sides of a thin part, which face apart, stay apart, as do surfaces facing alike a little more than
 * `depth` apart, such as a floor and what lies under it. A point any channel of which is unknown, NaN, adds nothing
 * and stays unknown.
 */
export function smoothed(points: Float32Array, channels: Float32Array[], cell: number, depth: number): Float32Array[] {
  const count = points.length / 6;
  const [low, high] = [
    [Infinity, Infinity, Infinity],
    [-Infinity, -Infinity, -Infinity],
  ];
  for (let i = 0; i < count; i++) for (let k = 0; k < 3; k++) [low[k], high[k]] = [Math.min(low[k], points[6 * i + k]), Math.max(high[k], points[6 * i + k])];
  if (high.some((h, k) => (h - low[k]) / depth + 2 >= CELLS)) throw new Error("@drawcall/mesh: the scene spans too many texels of its baked map to smooth");
  const slots = new Map<number, number>();
  const weights: number[] = [];
  const sums: number[] = [];
  const known = (i: number) => channels.every((channel) => !Number.isNaN(channel[i]));
  /** Calls `visit` with the slot and weight of each grid corner and axis side point `i` splats into. */
  const corners = (i: number, visit: (slot: number, weight: number) => void) => {
    for (let axis = 0; axis < 3; axis++) {
      const n = points[6 * i + 3 + axis];
      if (n * n < 1e-3) continue;
      const side = 2 * axis + (n < 0 ? 1 : 0);
      const u = [0, 1, 2].map((k) => (points[6 * i + k] - low[k]) / (k === axis ? depth : cell) + 0.5);
      const base = u.map(Math.floor);
      const f = u.map((v, k) => v - base[k]);
      for (let c = 0; c < 8; c++) {
        const [dx, dy, dz] = [c & 1, (c >> 1) & 1, (c >> 2) & 1];
        const weight = n * n * (dx ? f[0] : 1 - f[0]) * (dy ? f[1] : 1 - f[1]) * (dz ? f[2] : 1 - f[2]);
        const key = (((base[0] + dx) * CELLS + base[1] + dy) * CELLS + base[2] + dz) * 6 + side;
        let slot = slots.get(key);
        if (slot === undefined) {
          slots.set(key, (slot = weights.length));
          weights.push(0);
          for (let k = 0; k < channels.length; k++) sums.push(0);
        }
        visit(slot, weight);
      }
    }
  };
  for (let i = 0; i < count; i++)
    if (known(i))
      corners(i, (slot, weight) => {
        weights[slot] += weight;
        channels.forEach((channel, k) => (sums[slot * channels.length + k] += weight * channel[i]));
      });
  const out = channels.map(() => new Float32Array(count).fill(NaN));
  for (let i = 0; i < count; i++) {
    if (!known(i)) continue;
    let total = 0;
    const value = channels.map(() => 0);
    corners(i, (slot, weight) => {
      total += weight;
      value.forEach((_, k) => (value[k] += (weight * sums[slot * channels.length + k]) / weights[slot]));
    });
    value.forEach((v, k) => (out[k][i] = v / total));
  }
  return out;
}
