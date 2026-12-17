/** Grid cells a side at most, whose corners, of six axis sides each, a key numbers exactly, below 2^53. */
const CELLS = 1 << 16;

/**
 * `channels`, values per point of `points` (x, y, z, nx, ny, nz each), smoothed in space across about `cell` along
 * surfaces and `depth` across them, each point only with those of its own surface of `surfaces` (see `surfacesOf`):
 * each splatted into the corners of the grid cell it lies in, by trilinear weights and, apart per axis and side, by the
 * squares of its normal's components, then read back from them alike, the cells of each axis's sides `depth` deep
 * along that axis. Light that varies slowly smooths so across charts, which a blur within each chart cannot, where a
 * surface is cut into many small ones, such as a curtain's folds or a wall around its windows; the two sides of a thin
 * part, which face apart, stay apart, as do surfaces facing alike a little more than `depth` apart, such as a floor and
 * what lies under it. A point any channel of which is unknown, NaN, adds nothing and stays unknown.
 */
export function smoothed(points: Float32Array, surfaces: Uint32Array, channels: Float32Array[], cell: number, depth: number): Float32Array[] {
  const count = points.length / 6;
  const [low, high] = [
    [Infinity, Infinity, Infinity],
    [-Infinity, -Infinity, -Infinity],
  ];
  for (let i = 0; i < count; i++) for (let k = 0; k < 3; k++) [low[k], high[k]] = [Math.min(low[k], points[6 * i + k]), Math.max(high[k], points[6 * i + k])];
  if (high.some((h, k) => (h - low[k]) / depth + 2 >= CELLS)) throw new Error("@drawcall/mesh: the scene spans too many texels of its baked map to smooth");
  // Per surface, per grid corner and axis side, its slot in the sums.
  const slots = new Map<number, Map<number, number>>();
  const weights: number[] = [];
  const sums: number[] = [];
  const known = (i: number) => channels.every((channel) => !Number.isNaN(channel[i]));
  /** Calls `visit` with the slot and weight of each grid corner and axis side point `i` splats into. */
  const corners = (i: number, visit: (slot: number, weight: number) => void) => {
    let surface = slots.get(surfaces[i]);
    if (!surface) slots.set(surfaces[i], (surface = new Map()));
    for (let axis = 0; axis < 3; axis++) {
      const n = points[6 * i + 3 + axis];
      if (n * n < 1e-3) continue;
      const side = 2 * axis + (n < 0 ? 1 : 0);
      const x = (points[6 * i] - low[0]) / (axis === 0 ? depth : cell) + 0.5;
      const y = (points[6 * i + 1] - low[1]) / (axis === 1 ? depth : cell) + 0.5;
      const z = (points[6 * i + 2] - low[2]) / (axis === 2 ? depth : cell) + 0.5;
      const bx = Math.floor(x),
        by = Math.floor(y),
        bz = Math.floor(z);
      const fx = x - bx,
        fy = y - by,
        fz = z - bz;
      for (let c = 0; c < 8; c++) {
        const [dx, dy, dz] = [c & 1, (c >> 1) & 1, (c >> 2) & 1];
        const weight = n * n * (dx ? fx : 1 - fx) * (dy ? fy : 1 - fy) * (dz ? fz : 1 - fz);
        // A sample on a grid plane contributes nothing to the opposite corners. They may have zero total weight.
        if (weight === 0) continue;
        const key = (((bx + dx) * CELLS + by + dy) * CELLS + bz + dz) * 6 + side;
        let slot = surface.get(key);
        if (slot === undefined) {
          surface.set(key, (slot = weights.length));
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
        for (let k = 0; k < channels.length; k++) sums[slot * channels.length + k] += weight * channels[k][i];
      });
  const out = channels.map(() => new Float32Array(count).fill(NaN));
  const value = new Float64Array(channels.length);
  for (let i = 0; i < count; i++) {
    if (!known(i)) continue;
    let total = 0;
    value.fill(0);
    corners(i, (slot, weight) => {
      total += weight;
      for (let k = 0; k < channels.length; k++) value[k] += (weight * sums[slot * channels.length + k]) / weights[slot];
    });
    for (let k = 0; k < channels.length; k++) out[k][i] = value[k] / total;
  }
  return out;
}
