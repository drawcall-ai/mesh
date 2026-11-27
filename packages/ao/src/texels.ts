import type { BatchData } from "@drawcall/merge";

/** The texels of a `width`×`height` AO map that `batches` cover, and where on their surfaces each lies. */
export interface Texels {
  width: number;
  height: number;
  /** Each covered texel's index in the map, row by row from v = 0. */
  indices: Uint32Array;
  /** Per covered texel x, y, z, then its unit normal, `offset` off the surface along it. */
  points: Float32Array<ArrayBuffer>;
}

/** The texels whose centres `batches`' triangles cover in their AO map, each the first triangle's that covers it. */
export function texelsOf(batches: BatchData[], width: number, height: number, offset: number): Texels {
  const owned = new Uint8Array(width * height);
  const indices: number[] = [];
  let points = new Float32Array(1 << 16);
  let count = 0;
  for (const { position: p, normal: n, aoUv, index } of batches) {
    if (!aoUv) continue;
    for (let t = 0; t < index.length; t += 3) {
      const [a, b, c] = [index[t], index[t + 1], index[t + 2]];
      const [ax, ay, bx, by, cx, cy] = [a, b, c].flatMap((v) => [(aoUv[2 * v] / 65535) * width, (aoUv[2 * v + 1] / 65535) * height]);
      const area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
      if (Math.abs(area) < 1e-12) continue;
      const [x0, x1] = [Math.max(0, Math.floor(Math.min(ax, bx, cx))), Math.min(width - 1, Math.ceil(Math.max(ax, bx, cx)))];
      const [y0, y1] = [Math.max(0, Math.floor(Math.min(ay, by, cy))), Math.min(height - 1, Math.ceil(Math.max(ay, by, cy)))];
      for (let y = y0; y <= y1; y++)
        for (let x = x0; x <= x1; x++) {
          const texel = y * width + x;
          if (owned[texel]) continue;
          // Barycentric weights of the texel's centre.
          const [px, py] = [x + 0.5, y + 0.5];
          const wb = ((px - ax) * (cy - ay) - (cx - ax) * (py - ay)) / area,
            wc = ((bx - ax) * (py - ay) - (px - ax) * (by - ay)) / area,
            wa = 1 - wb - wc;
          if (wa < 0 || wb < 0 || wc < 0) continue;
          owned[texel] = 1;
          if ((count + 1) * 6 > points.length) {
            const grown = new Float32Array(points.length * 2);
            grown.set(points);
            points = grown;
          }
          const at = (array: Float32Array, k: number) => wa * array[3 * a + k] + wb * array[3 * b + k] + wc * array[3 * c + k];
          const normal = [at(n, 0), at(n, 1), at(n, 2)];
          const length = Math.hypot(...normal) || 1;
          for (let k = 0; k < 3; k++) {
            points[6 * count + 3 + k] = normal[k] / length;
            points[6 * count + k] = at(p, k) + (offset * normal[k]) / length;
          }
          indices.push(texel);
          count++;
        }
    }
  }
  return { width, height, indices: Uint32Array.from(indices), points: points.slice(0, count * 6) };
}

/**
 * The AO map from the traced texels: per texel its AO and the share of its rays that met a back face first, as
 * `Tracer.trace` gives them. Texels inside solids, whose AO was traced from within, and texels no triangle covers take
 * the mean of their known neighbours, spreading over a few texels: the padding between charts that filtering reads,
 * and the visible surface next to a buried one, then carry its AO rather than black.
 */
export function aoMapOf({ width, height, indices }: Texels, traced: Float32Array, hidden: number): Uint8Array {
  const ao = new Float32Array(width * height);
  const known = new Uint8Array(width * height);
  indices.forEach((texel, i) => {
    ao[texel] = traced[2 * i];
    known[texel] = traced[2 * i + 1] < hidden ? 1 : 0;
  });
  const covered = new Uint8Array(width * height);
  for (const texel of indices) covered[texel] = 1;
  const neighbours = function* (texel: number) {
    const [x, y] = [texel % width, Math.floor(texel / width)];
    for (let dy = -1; dy <= 1; dy++)
      for (let dx = -1; dx <= 1; dx++) if ((dx || dy) && x + dx >= 0 && y + dy >= 0 && x + dx < width && y + dy < height) yield (y + dy) * width + x + dx;
  };
  // Each pass fills the unknown texels next to known ones. Hidden texels no visible one reaches keep their traced AO.
  let frontier = new Set<number>();
  for (const texel of indices) if (known[texel]) for (const next of neighbours(texel)) if (!known[next]) frontier.add(next);
  for (let pass = 0; pass < 8 && frontier.size; pass++) {
    const filled: [number, number][] = [];
    for (const texel of frontier) {
      let sum = 0,
        count = 0;
      for (const next of neighbours(texel))
        if (known[next]) {
          sum += ao[next];
          count++;
        }
      filled.push([texel, sum / count]);
    }
    frontier = new Set();
    for (const [texel, value] of filled) {
      ao[texel] = value;
      known[texel] = 1;
    }
    for (const [texel] of filled) for (const next of neighbours(texel)) if (!known[next]) frontier.add(next);
  }
  return Uint8Array.from(ao, (v, texel) => (known[texel] || covered[texel] ? Math.round(Math.min(1, Math.max(0, v)) * 255) : 255));
}
