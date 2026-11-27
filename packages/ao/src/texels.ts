import type { UnwrappedBatch } from "./unwrap.ts";

/** The texels of a `width`×`height` AO map that bilinear filtering reads on charts, and where on their surfaces each lies. */
export interface Texels {
  width: number;
  height: number;
  /** Each traced texel's index in the map, row by row from v = 0. */
  indices: Uint32Array;
  /** Per traced texel x, y, z, then its unit normal, `offset` off the surface along it. */
  points: Float32Array<ArrayBuffer>;
  /** Per texel of the map the chart it belongs to, or -1. */
  charts: Int32Array;
}

/**
 * The texels of the map that bilinear filtering reads on the charts of `batches`: those whose centre a triangle covers,
 * traced there, and those within a texel of one, traced at the point of the nearest triangle closest to their centre.
 */
export function texelsOf(batches: UnwrappedBatch[], width: number, height: number, offset: number): Texels {
  // Per texel its distance in texels to the triangle it is traced on, and where in the points that sample sits.
  const distance = new Float32Array(width * height).fill(Infinity);
  const slot = new Int32Array(width * height).fill(-1);
  const charts = new Int32Array(width * height).fill(-1);
  const indices: number[] = [];
  let points = new Float32Array(1 << 16);
  for (const { batch, charts: triangleCharts } of batches) {
    const { position: p, normal: n, aoUv, index } = batch;
    if (!aoUv) continue;
    for (let t = 0; t < index.length / 3; t++) {
      const chart = triangleCharts[t];
      if (chart < 0) continue;
      const [a, b, c] = [index[3 * t], index[3 * t + 1], index[3 * t + 2]];
      const uv: [number, number][] = [a, b, c].map((v) => [(aoUv[2 * v] / 65535) * width, (aoUv[2 * v + 1] / 65535) * height]);
      const area = (uv[1][0] - uv[0][0]) * (uv[2][1] - uv[0][1]) - (uv[2][0] - uv[0][0]) * (uv[1][1] - uv[0][1]);
      if (Math.abs(area) < 1e-12) continue;
      const [x0, x1] = [Math.max(0, Math.floor(Math.min(...uv.map(([x]) => x)) - 1)), Math.min(width - 1, Math.ceil(Math.max(...uv.map(([x]) => x)) + 1))];
      const [y0, y1] = [Math.max(0, Math.floor(Math.min(...uv.map(([, y]) => y)) - 1)), Math.min(height - 1, Math.ceil(Math.max(...uv.map(([, y]) => y)) + 1))];
      for (let y = y0; y <= y1; y++)
        for (let x = x0; x <= x1; x++) {
          const texel = y * width + x;
          if (distance[texel] === 0) continue;
          const [weights, d] = closest(uv, area, x + 0.5, y + 0.5);
          // Bilinear filtering reads texels within one of a sampled point.
          if (d >= Math.min(distance[texel], 1)) continue;
          distance[texel] = d;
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
          const at = (array: Float32Array, k: number) => weights[0] * array[3 * a + k] + weights[1] * array[3 * b + k] + weights[2] * array[3 * c + k];
          const normal = [at(n, 0), at(n, 1), at(n, 2)];
          const length = Math.hypot(...normal) || 1;
          const o = 6 * slot[texel];
          for (let k = 0; k < 3; k++) {
            points[o + 3 + k] = normal[k] / length;
            points[o + k] = at(p, k) + (offset * normal[k]) / length;
          }
        }
    }
  }
  return { width, height, indices: Uint32Array.from(indices), points: points.slice(0, indices.length * 6), charts };
}

/** The barycentric weights of the point of triangle `uv` closest to (x, y), and its distance; 0 inside. */
function closest(uv: [number, number][], area: number, x: number, y: number): [[number, number, number], number] {
  const [[ax, ay], [bx, by], [cx, cy]] = uv;
  const wb = ((x - ax) * (cy - ay) - (cx - ax) * (y - ay)) / area,
    wc = ((bx - ax) * (y - ay) - (x - ax) * (by - ay)) / area;
  if (wb >= 0 && wc >= 0 && wb + wc <= 1) return [[1 - wb - wc, wb, wc], 0];
  // Outside: the closest point of the nearest side.
  let best: [[number, number, number], number] = [[1, 0, 0], Infinity];
  for (let q = 0; q < 3; q++) {
    const [u, v] = [uv[q], uv[(q + 1) % 3]];
    const [dx, dy] = [v[0] - u[0], v[1] - u[1]];
    const s = Math.max(0, Math.min(1, ((x - u[0]) * dx + (y - u[1]) * dy) / (dx * dx + dy * dy || 1)));
    const d = Math.hypot(x - u[0] - s * dx, y - u[1] - s * dy);
    if (d < best[1]) {
      const weights: [number, number, number] = [0, 0, 0];
      weights[q] = 1 - s;
      weights[(q + 1) % 3] = s;
      best = [weights, d];
    }
  }
  return best;
}

/**
 * The AO map from the traced texels: per texel its AO and the share of its rays that met a back face first, as
 * `Tracer.trace` gives them, and the white block at `white`. Texels inside solids, whose AO was traced from within,
 * and the padding around charts take the mean of their known neighbours of the same chart, spreading over a few
 * texels: the visible surface next to a buried one then carries its AO rather than black, and coarser mip levels
 * average each chart with its own padding.
 */
export function aoMapOf({ width, height, indices, charts }: Texels, traced: Float32Array, hidden: number, white: [number, number]): Uint8Array {
  const ao = new Float32Array(width * height).fill(1);
  const known = new Uint8Array(width * height);
  indices.forEach((texel, i) => {
    ao[texel] = traced[2 * i];
    known[texel] = traced[2 * i + 1] < hidden ? 1 : 0;
  });
  for (let y = white[1]; y < white[1] + 4; y++) for (let x = white[0]; x < white[0] + 4; x++) known[y * width + x] = 1;
  // Each pass fills the unknown texels next to known ones of a chart; a padding texel joins the first chart reaching it.
  let frontier: number[] = [];
  const queued = new Uint8Array(width * height);
  const queueAround = (texel: number) => {
    const [x, y] = [texel % width, (texel / width) | 0];
    for (let dy = -1; dy <= 1; dy++)
      for (let dx = -1; dx <= 1; dx++) {
        const [nx, ny] = [x + dx, y + dy];
        if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
        const next = ny * width + nx;
        if (known[next] || queued[next]) continue;
        queued[next] = 1;
        frontier.push(next);
      }
  };
  for (const texel of indices) if (known[texel]) queueAround(texel);
  const filled = new Float32Array(width * height);
  for (let pass = 0; pass < 8 && frontier.length; pass++) {
    const fill: number[] = [];
    for (const texel of frontier) {
      queued[texel] = 0;
      const [x, y] = [texel % width, (texel / width) | 0];
      let chart = charts[texel],
        sum = 0,
        count = 0;
      for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) {
          const [nx, ny] = [x + dx, y + dy];
          if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
          const next = ny * width + nx;
          if (!known[next] || charts[next] < 0) continue;
          if (chart < 0) chart = charts[next];
          if (charts[next] !== chart) continue;
          sum += ao[next];
          count++;
        }
      if (!count) continue;
      filled[texel] = sum / count;
      charts[texel] = chart;
      fill.push(texel);
    }
    frontier = [];
    for (const texel of fill) {
      ao[texel] = filled[texel];
      known[texel] = 1;
    }
    for (const texel of fill) queueAround(texel);
  }
  return Uint8Array.from(ao, (v) => Math.round(Math.min(1, Math.max(0, v)) * 255));
}
