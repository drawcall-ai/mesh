import type { BatchData } from "@drawcall/merge";

/** Cells a grid axis spans either side of 0, which a cell's key packs three of. */
const SPAN = 1 << 16;

/**
 * Per receiver, its triangles that no occluder comes near: none outside their plane and in front of it has a box
 * within `radius` of theirs. AO there is 1, as no ray meets anything within the radius. The test is conservative, by
 * boxes, so it may miss an open triangle but never takes an occluded one for open. Occluders are found through a grid
 * of cells `radius` wide.
 */
export function openTriangles(receivers: BatchData[], occluders: BatchData[], radius: number): Set<number>[] {
  const cell = (v: number) => Math.min(SPAN - 1, Math.max(-SPAN, Math.floor(v / radius))) + SPAN;
  const key = (x: number, y: number, z: number) => (x * 2 * SPAN + y) * 2 * SPAN + z;
  // Per occluder its corners, nine coordinates, and its box, least then greatest corner.
  let total = 0;
  for (const { index } of occluders) total += index.length / 3;
  const corners = new Float64Array(9 * total),
    boxes = new Float64Array(6 * total);
  const cells = new Map<number, number[]>();
  let o = 0;
  for (const { position: p, index } of occluders)
    for (let t = 0; t < index.length; t += 3, o++) {
      for (let q = 0; q < 3; q++) for (let k = 0; k < 3; k++) corners[9 * o + 3 * q + k] = p[3 * index[t + q] + k];
      boxOf(corners, 9 * o, boxes, 6 * o, 0);
      for (let x = cell(boxes[6 * o]); x <= cell(boxes[6 * o + 3]); x++)
        for (let y = cell(boxes[6 * o + 1]); y <= cell(boxes[6 * o + 4]); y++)
          for (let z = cell(boxes[6 * o + 2]); z <= cell(boxes[6 * o + 5]); z++) {
            const list = cells.get(key(x, y, z));
            if (list) list.push(o);
            else cells.set(key(x, y, z), [o]);
          }
    }
  // The receiver triangle each occluder was last tested against, so that one in several cells is tested once.
  const tested = new Int32Array(total).fill(-1);
  const triangle = new Float64Array(9),
    box = new Float64Array(6);
  let tests = 0;
  return receivers.map(({ position: p, index }) => {
    const open = new Set<number>();
    for (let t = 0; t < index.length / 3; t++, tests++) {
      for (let q = 0; q < 3; q++) for (let k = 0; k < 3; k++) triangle[3 * q + k] = p[3 * index[3 * t + q] + k];
      boxOf(triangle, 0, box, 0, radius);
      const [ux, uy, uz] = [triangle[3] - triangle[0], triangle[4] - triangle[1], triangle[5] - triangle[2]];
      const [vx, vy, vz] = [triangle[6] - triangle[0], triangle[7] - triangle[1], triangle[8] - triangle[2]];
      const [nx, ny, nz] = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
      const length = Math.hypot(nx, ny, nz);
      if (!length) continue;
      const offset = (nx * triangle[0] + ny * triangle[1] + nz * triangle[2]) / length;
      // In the triangle's plane, as it and the rest of its flat face are, or wholly behind it, an occluder hides
      // nothing.
      const ahead = (c: number) => (nx * corners[c] + ny * corners[c + 1] + nz * corners[c + 2]) / length - offset > 1e-4 * radius;
      let near = false;
      for (let x = cell(box[0]); x <= cell(box[3]) && !near; x++)
        for (let y = cell(box[1]); y <= cell(box[4]) && !near; y++)
          for (let z = cell(box[2]); z <= cell(box[5]) && !near; z++)
            for (const o of cells.get(key(x, y, z)) ?? []) {
              if (tested[o] === tests) continue;
              tested[o] = tests;
              const b = 6 * o;
              if (
                boxes[b] > box[3] ||
                boxes[b + 1] > box[4] ||
                boxes[b + 2] > box[5] ||
                boxes[b + 3] < box[0] ||
                boxes[b + 4] < box[1] ||
                boxes[b + 5] < box[2]
              )
                continue;
              if (ahead(9 * o) || ahead(9 * o + 3) || ahead(9 * o + 6)) {
                near = true;
                break;
              }
            }
      if (!near) open.add(t);
    }
    return open;
  });
}

/** The box around the triangle at `corners[c]`, nine coordinates, grown by `margin`, written to `out[b]`: least then greatest corner. */
function boxOf(corners: Float64Array, c: number, out: Float64Array, b: number, margin: number): void {
  for (let k = 0; k < 3; k++) {
    out[b + k] = Math.min(corners[c + k], corners[c + 3 + k], corners[c + 6 + k]) - margin;
    out[b + 3 + k] = Math.max(corners[c + k], corners[c + 3 + k], corners[c + 6 + k]) + margin;
  }
}
