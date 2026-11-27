import { byteOf } from "./encoding.ts";
import { BLOCK, LEVELS, type Block, type UnwrappedBatch } from "./unwrap.ts";

/** The texels of a `width`×`height` baked map that bilinear filtering reads on charts, and where on their surfaces each lies. */
export interface Texels {
  width: number;
  height: number;
  /** Each traced texel's index in the map, row by row from v = 0. */
  indices: Uint32Array;
  /** Per traced texel the point of the surface it is traced at, x, y, z, then its unit normal. */
  points: Float32Array<ArrayBuffer>;
  /** Per texel of the map the chart it belongs to, or -1. */
  charts: Int32Array;
}

/**
 * The texels of the map that bilinear filtering reads on the charts of `batches`: those whose centre a triangle covers,
 * traced there, and those within a texel of one, traced at the point of the nearest triangle closest to their centre;
 * on back charts, along the normal turned around.
 */
export function texelsOf(batches: UnwrappedBatch[], width: number, height: number): Texels {
  // Per texel its distance in texels to the triangle it is traced on, in 254ths of a texel, 255 for none within one,
  // and where in the points that sample sits.
  const distance = new Uint8Array(width * height).fill(255);
  const slot = new Int32Array(width * height).fill(-1);
  const charts = new Int32Array(width * height).fill(-1);
  const indices: number[] = [];
  let points = new Float32Array(1 << 16);
  const weights = new Float64Array(3);
  const sides = batches.flatMap(({ batch, charts, backCharts }) => [
    { batch, uvs: batch.bakedUv, triangleCharts: charts, facing: 1 },
    { batch, uvs: batch.bakedBackUv, triangleCharts: backCharts, facing: -1 },
  ]);
  for (const { batch, uvs: bakedUv, triangleCharts, facing } of sides) {
    const { position: p, normal: n, index } = batch;
    if (!bakedUv || !triangleCharts) continue;
    for (let t = 0; t < index.length / 3; t++) {
      const chart = triangleCharts[t];
      if (chart < 0) continue;
      const [a, b, c] = [index[3 * t], index[3 * t + 1], index[3 * t + 2]];
      const [ax, ay] = [(bakedUv[2 * a] / 65535) * width, (bakedUv[2 * a + 1] / 65535) * height];
      const [bx, by] = [(bakedUv[2 * b] / 65535) * width, (bakedUv[2 * b + 1] / 65535) * height];
      const [cx, cy] = [(bakedUv[2 * c] / 65535) * width, (bakedUv[2 * c + 1] / 65535) * height];
      const area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
      if (Math.abs(area) < 1e-12) continue;
      const x0 = Math.max(0, Math.floor(Math.min(ax, bx, cx) - 1)),
        x1 = Math.min(width - 1, Math.ceil(Math.max(ax, bx, cx) + 1));
      const y0 = Math.max(0, Math.floor(Math.min(ay, by, cy) - 1)),
        y1 = Math.min(height - 1, Math.ceil(Math.max(ay, by, cy) + 1));
      for (let y = y0; y <= y1; y++)
        for (let x = x0; x <= x1; x++) {
          const texel = y * width + x;
          if (distance[texel] === 0) continue;
          const d = closest(ax, ay, bx, by, cx, cy, area, x + 0.5, y + 0.5, weights);
          // Bilinear filtering reads texels within one of a sampled point.
          const steps = Math.floor(d * 254);
          if (d >= 1 || steps >= distance[texel]) continue;
          distance[texel] = steps;
          charts[texel] = chart;
          if (slot[texel] < 0) {
            slot[texel] = indices.length;
            indices.push(texel);
            if (indices.length * 6 > points.length) {
              const grown = new Float32Array(points.length * 2);
              grown.set(points);
              points = grown;
            }
          }
          // A texel past the triangle is traced half a texel inside it rather than on its edge, which at an inner corner
          // lies in the other surface's plane, from which rays leave the room.
          if (d > 0) pullInside(ax, ay, bx, by, cx, cy, area, weights);
          const [wa, wb, wc] = weights;
          const nx = wa * n[3 * a] + wb * n[3 * b] + wc * n[3 * c],
            ny = wa * n[3 * a + 1] + wb * n[3 * b + 1] + wc * n[3 * c + 1],
            nz = wa * n[3 * a + 2] + wb * n[3 * b + 2] + wc * n[3 * c + 2];
          const length = facing * (Math.hypot(nx, ny, nz) || 1);
          const o = 6 * slot[texel];
          points[o + 3] = nx / length;
          points[o + 4] = ny / length;
          points[o + 5] = nz / length;
          points[o] = wa * p[3 * a] + wb * p[3 * b] + wc * p[3 * c];
          points[o + 1] = wa * p[3 * a + 1] + wb * p[3 * b + 1] + wc * p[3 * c + 1];
          points[o + 2] = wa * p[3 * a + 2] + wb * p[3 * b + 2] + wc * p[3 * c + 2];
        }
    }
  }
  return {
    width,
    height,
    indices: Uint32Array.from(indices),
    points: points.slice(0, indices.length * 6),
    charts,
  };
}

/**
 * The distance from (x, y) to the triangle a, b, c of signed doubled `area`, 0 inside, with the barycentric weights of
 * its closest point written to `weights`.
 */
function closest(ax: number, ay: number, bx: number, by: number, cx: number, cy: number, area: number, x: number, y: number, weights: Float64Array): number {
  const wb = ((x - ax) * (cy - ay) - (cx - ax) * (y - ay)) / area,
    wc = ((bx - ax) * (y - ay) - (x - ax) * (by - ay)) / area;
  const wa = 1 - wb - wc;
  if (wa >= 0 && wb >= 0 && wc >= 0) {
    weights[0] = wa;
    weights[1] = wb;
    weights[2] = wc;
    return 0;
  }
  // A weight is the signed distance to the opposite side's line over the triangle's height there: past a texel from
  // any of those lines, the point is past a texel from the triangle.
  if (
    wa * Math.abs(area) < -Math.hypot(cx - bx, cy - by) ||
    wb * Math.abs(area) < -Math.hypot(ax - cx, ay - cy) ||
    wc * Math.abs(area) < -Math.hypot(bx - ax, by - ay)
  )
    return Infinity;
  // Outside: the closest point of the nearest side.
  const ab = toEdge(0, x, y, ax, ay, bx, by),
    bc = toEdge(1, x, y, bx, by, cx, cy),
    ca = toEdge(2, x, y, cx, cy, ax, ay);
  const best = Math.min(ab, bc, ca);
  const [q, s] = best === ab ? [0, along[0]] : best === bc ? [1, along[1]] : [2, along[2]];
  weights[q] = 1 - s;
  weights[(q + 1) % 3] = s;
  weights[(q + 2) % 3] = 0;
  return best;
}

/**
 * `weights`, a point on the edge of the triangle a, b, c of signed doubled `area`, moved half a texel toward its
 * centroid, or to it for a triangle that small.
 */
function pullInside(ax: number, ay: number, bx: number, by: number, cx: number, cy: number, area: number, weights: Float64Array): void {
  const [x, y] = [weights[0] * ax + weights[1] * bx + weights[2] * cx, weights[0] * ay + weights[1] * by + weights[2] * cy];
  const [dx, dy] = [(ax + bx + cx) / 3 - x, (ay + by + cy) / 3 - y];
  const step = Math.min(1, 0.5 / (Math.hypot(dx, dy) || 1));
  const [px, py] = [x + dx * step, y + dy * step];
  weights[1] = ((px - ax) * (cy - ay) - (cx - ax) * (py - ay)) / area;
  weights[2] = ((bx - ax) * (py - ay) - (px - ax) * (by - ay)) / area;
  weights[0] = 1 - weights[1] - weights[2];
}

/** Per edge of the triangle `closest` last measured, where along it its closest point lies, from 0 to 1. */
const along = new Float64Array(3);

/** The distance from (x, y) to edge `k`, from u to v, with where along it the closest point lies stored in `along`. */
function toEdge(k: number, x: number, y: number, ux: number, uy: number, vx: number, vy: number): number {
  const dx = vx - ux,
    dy = vy - uy;
  const s = Math.max(0, Math.min(1, ((x - ux) * dx + (y - uy) * dy) / (dx * dx + dy * dy || 1)));
  along[k] = s;
  return Math.hypot(x - ux - s * dx, y - uy - s * dy);
}

/** Passes of filling unknown texels from known ones of their chart, each reaching a texel further. */
const FILL = 8;

/** A channel of the map: per traced texel its value, NaN inside a solid; how its values are written to bytes; and its white block's value. */
export interface Channel {
  traced: Float32Array;
  encode: (value: number) => number;
  white: number;
}

/**
 * The map's mip levels, down to 1×1, from the traced texels, a byte per channel of `channels` per texel, interleaved,
 * and the white block at `block`. The visible texels are first smoothed within their chart. Texels inside solids and
 * the padding around charts then take the mean of their known neighbours of the same chart, spreading a few texels:
 * the visible surface next to a buried one carries its values rather than black. Each coarser level averages each
 * texel's chart alone, its chart the one most of the texels it covers belong to, and fills its padding again while the
 * padding keeps charts apart. Texels no visible one reaches, such as charts wholly inside solids, are 1, which costs the
 * stored map nothing.
 */
export function levelsOf({ width, height, indices, charts }: Texels, channels: Channel[], block: Block): Uint8Array<ArrayBuffer>[] {
  // The texels' charts become the finest level's, which fill and the blocks add to.
  const values = channels.map(() => new Float32Array(width * height).fill(1));
  let level: Level = { width, height, values, known: new Uint8Array(width * height), charts: charts.slice() };
  indices.forEach((texel, i) => {
    if (channels.some(({ traced }) => Number.isNaN(traced[i]))) return;
    channels.forEach(({ traced }, c) => (values[c][texel] = traced[i]));
    level.known[texel] = 1;
  });
  // The white block as a chart of its own.
  let chart = 0;
  for (const c of charts) chart = Math.max(chart, c + 1);
  for (let y = block.y; y < block.y + BLOCK; y++)
    for (let x = block.x; x < block.x + BLOCK; x++) {
      level.known[y * width + x] = 1;
      channels.forEach(({ white }, c) => (values[c][y * width + x] = white));
      level.charts[y * width + x] = chart;
    }
  smooth(level);
  fill(level, FILL);
  const out = [bytesOf(level, channels)];
  while (level.width > 1 || level.height > 1) {
    level = coarser(level);
    // Past the levels the padding keeps apart, charts meet, where the map is seen from too far for it to show.
    if (out.length < LEVELS) fill(level, 2);
    out.push(bytesOf(level, channels));
  }
  return out;
}

/** One mip level of the map as it is made: per channel and texel its value, per texel whether it is known, and its chart or -1. */
interface Level {
  width: number;
  height: number;
  values: Float32Array[];
  known: Uint8Array;
  charts: Int32Array;
}

/** `level` with `passes` rings of its unknown texels around known ones filled with the mean of their chart's known neighbours. */
function fill({ width, height, values, known, charts }: Level, passes: number): void {
  const queued = new Uint8Array(width * height);
  let frontier = new Int32Array(1024);
  let size = 0;
  const queueAround = (texel: number) => {
    const x = texel % width,
      y = (texel - x) / width;
    for (let ny = Math.max(0, y - 1); ny <= Math.min(height - 1, y + 1); ny++)
      for (let nx = Math.max(0, x - 1); nx <= Math.min(width - 1, x + 1); nx++) {
        const next = ny * width + nx;
        if (known[next] || queued[next]) continue;
        queued[next] = 1;
        if (size === frontier.length) {
          const grown = new Int32Array(size * 2);
          grown.set(frontier);
          frontier = grown;
        }
        frontier[size++] = next;
      }
  };
  for (let texel = 0; texel < width * height; texel++) if (known[texel] && charts[texel] >= 0) queueAround(texel);
  const sums = new Float64Array(values.length);
  for (let pass = 0; pass < passes && size; pass++) {
    const current = frontier.slice(0, size);
    // The values each texel filled this pass takes, by its place among them.
    const means = values.map(() => new Float32Array(size));
    size = 0;
    let filled = 0;
    for (const texel of current) {
      queued[texel] = 0;
      const x = texel % width,
        y = (texel - x) / width;
      let chart = charts[texel],
        count = 0;
      sums.fill(0);
      for (let ny = Math.max(0, y - 1); ny <= Math.min(height - 1, y + 1); ny++)
        for (let nx = Math.max(0, x - 1); nx <= Math.min(width - 1, x + 1); nx++) {
          const next = ny * width + nx;
          if (!known[next] || charts[next] < 0) continue;
          // A padding texel joins the first chart reaching it.
          if (chart < 0) chart = charts[next];
          if (charts[next] !== chart) continue;
          for (let c = 0; c < values.length; c++) sums[c] += values[c][next];
          count++;
        }
      if (!count) continue;
      for (let c = 0; c < values.length; c++) means[c][filled] = sums[c] / count;
      charts[texel] = chart;
      current[filled++] = texel;
    }
    for (let i = 0; i < filled; i++) {
      for (let c = 0; c < values.length; c++) values[c][current[i]] = means[c][i];
      known[current[i]] = 1;
    }
    for (let i = 0; i < filled; i++) queueAround(current[i]);
  }
}

/**
 * `level`'s known texels each averaged with its known neighbours of the same chart, weighted 4 to itself, 2 to a side
 * and 1 to a corner: the rays of neighbouring texels point different ways, and the average evens out their noise.
 */
function smooth({ width, height, values: channels, known, charts }: Level): void {
  for (const values of channels) {
    // The rows above and at the one being smoothed as they were, and the row smoothed, so that only rows are copied.
    let [above, at] = [new Float32Array(width), values.slice(0, width)];
    const smoothed = new Float32Array(width);
    for (let y = 0; y < height; y++) {
      const rows = [above, at];
      for (let x = 0; x < width; x++) {
        const texel = y * width + x;
        smoothed[x] = values[texel];
        if (!known[texel]) continue;
        let sum = 0,
          weights = 0;
        for (let ny = Math.max(0, y - 1); ny <= Math.min(height - 1, y + 1); ny++)
          for (let nx = Math.max(0, x - 1); nx <= Math.min(width - 1, x + 1); nx++) {
            const next = ny * width + nx;
            if (!known[next] || charts[next] !== charts[texel]) continue;
            const weight = 4 >> (Math.abs(nx - x) + Math.abs(ny - y));
            sum += weight * (ny > y ? values[next] : rows[ny - y + 1][nx]);
            weights += weight;
          }
        smoothed[x] = sum / weights;
      }
      [above, at] = [at, y + 1 < height ? values.slice((y + 1) * width, (y + 2) * width) : at];
      values.set(smoothed, y * width);
    }
  }
}

/** The next coarser level of `level`: each texel the mean of the known texels it covers of the chart most of them belong to. */
function coarser(level: Level): Level {
  const width = Math.max(1, level.width >> 1),
    height = Math.max(1, level.height >> 1);
  const values = level.values.map(() => new Float32Array(width * height).fill(1)),
    known = new Uint8Array(width * height),
    charts = new Int32Array(width * height).fill(-1);
  const covered = [0, 0, 0, 0];
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      let count = 0;
      for (let dy = 0; dy < 2; dy++)
        for (let dx = 0; dx < 2; dx++) {
          const [fx, fy] = [Math.min(level.width - 1, 2 * x + dx), Math.min(level.height - 1, 2 * y + dy)];
          const texel = fy * level.width + fx;
          if (level.known[texel] && level.charts[texel] >= 0) covered[count++] = texel;
        }
      if (!count) continue;
      let chart = -1,
        most = 0;
      for (let i = 0; i < count; i++) {
        let same = 0;
        for (let j = 0; j < count; j++) if (level.charts[covered[j]] === level.charts[covered[i]]) same++;
        if (same > most) [chart, most] = [level.charts[covered[i]], same];
      }
      const texel = y * width + x;
      level.values.forEach((finer, c) => {
        let sum = 0;
        for (let i = 0; i < count; i++) if (level.charts[covered[i]] === chart) sum += finer[covered[i]];
        values[c][texel] = sum / most;
      });
      known[texel] = 1;
      charts[texel] = chart;
    }
  return { width, height, values, known, charts };
}

/** `level` written to bytes, each channel as it encodes, interleaved. */
function bytesOf({ values }: Level, channels: Channel[]): Uint8Array<ArrayBuffer> {
  const count = channels.length;
  const bytes = new Uint8Array(values[0].length * count);
  channels.forEach(({ encode }, c) => {
    for (let i = 0; i < values[c].length; i++) bytes[count * i + c] = byteOf(values[c][i], encode);
  });
  return bytes;
}

/**
 * `traced`, a value per texel of `texels`, each the mean of those within `radius` texels of the same chart, unknown
 * ones (NaN) left out: twice across rows then columns, near a Gaussian. Light bounced once varies slowly, and a
 * texel's rays alone leave it noisy.
 */
export function blurred({ width, height, indices, charts }: Texels, traced: Float32Array, radius: number): Float32Array {
  const grid = new Float32Array(width * height).fill(NaN);
  indices.forEach((texel, i) => (grid[texel] = traced[i]));
  // Along each line of `count` texels `step` apart from `first`, the box mean within each run of known texels of one chart.
  const line = (first: number, count: number, step: number) => {
    const sums = new Float64Array(count + 1);
    for (let start = 0; start < count;) {
      const chart = charts[first + start * step];
      let end = start;
      while (end < count && !Number.isNaN(grid[first + end * step]) && charts[first + end * step] === chart) end++;
      if (end === start) {
        start++;
        continue;
      }
      for (let i = start; i < end; i++) sums[i + 1] = sums[i] + grid[first + i * step];
      for (let i = start; i < end; i++) {
        const [low, high] = [Math.max(start, i - radius), Math.min(end, i + radius + 1)];
        grid[first + i * step] = (sums[high] - sums[low]) / (high - low);
      }
      start = end;
    }
  };
  for (let pass = 0; pass < 2; pass++) {
    for (let y = 0; y < height; y++) line(y * width, width, 1);
    for (let x = 0; x < width; x++) line(x, height, width);
  }
  return Float32Array.from(indices, (texel, i) => (Number.isNaN(traced[i]) ? NaN : grid[texel]));
}
