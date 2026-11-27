import type { BatchData } from "@drawcall/merge";

/**
 * Per receiver, its triangles that no occluder comes near: none outside their plane and in front of it has a box
 * within `radius` of theirs. AO there is 1, as no ray meets anything within the radius. The test is conservative, by
 * boxes, so it may miss an open triangle but never takes an occluded one for open. Occluders are found through a grid
 * of cells `radius` wide.
 */
export function openTriangles(receivers: BatchData[], occluders: BatchData[], radius: number): Set<number>[] {
  const corners: number[] = [];
  const cells = new Map<string, number[]>();
  for (const { position: p, index } of occluders)
    for (let t = 0; t < index.length; t += 3) {
      const o = corners.length / 9;
      for (let q = 0; q < 3; q++) corners.push(p[3 * index[t + q]], p[3 * index[t + q] + 1], p[3 * index[t + q] + 2]);
      const [lo, hi] = bounds(corners, o);
      for (let x = Math.floor(lo[0] / radius); x <= Math.floor(hi[0] / radius); x++)
        for (let y = Math.floor(lo[1] / radius); y <= Math.floor(hi[1] / radius); y++)
          for (let z = Math.floor(lo[2] / radius); z <= Math.floor(hi[2] / radius); z++) {
            const key = `${x},${y},${z}`;
            const list = cells.get(key);
            if (list) list.push(o);
            else cells.set(key, [o]);
          }
    }
  return receivers.map(({ position: p, index }) => {
    const open = new Set<number>();
    const triangle: number[] = [];
    for (let t = 0; t < index.length / 3; t++) {
      triangle.length = 0;
      for (let q = 0; q < 3; q++) triangle.push(p[3 * index[3 * t + q]], p[3 * index[3 * t + q] + 1], p[3 * index[3 * t + q] + 2]);
      const [lo, hi] = bounds(triangle, 0).map((corner, side) => corner.map((v) => v + (side ? radius : -radius)));
      const u = [0, 1, 2].map((k) => triangle[3 + k] - triangle[k]),
        v = [0, 1, 2].map((k) => triangle[6 + k] - triangle[k]);
      const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
      const length = Math.hypot(...n);
      if (!length) continue;
      const normal = n.map((x) => x / length),
        offset = normal[0] * triangle[0] + normal[1] * triangle[1] + normal[2] * triangle[2];
      const seen = new Set<number>();
      let near = false;
      for (let x = Math.floor(lo[0] / radius); x <= Math.floor(hi[0] / radius) && !near; x++)
        for (let y = Math.floor(lo[1] / radius); y <= Math.floor(hi[1] / radius) && !near; y++)
          for (let z = Math.floor(lo[2] / radius); z <= Math.floor(hi[2] / radius) && !near; z++)
            for (const o of cells.get(`${x},${y},${z}`) ?? []) {
              if (seen.has(o)) continue;
              seen.add(o);
              const [olo, ohi] = bounds(corners, o);
              if ([0, 1, 2].some((k) => olo[k] > hi[k] || ohi[k] < lo[k])) continue;
              // In the triangle's plane, as it and the rest of its flat face are, or wholly behind it, it hides nothing.
              const ahead = [0, 1, 2].some(
                (q) =>
                  normal[0] * corners[9 * o + 3 * q] + normal[1] * corners[9 * o + 3 * q + 1] + normal[2] * corners[9 * o + 3 * q + 2] - offset > 1e-4 * radius,
              );
              if (ahead) {
                near = true;
                break;
              }
            }
      if (!near) open.add(t);
    }
    return open;
  });
}

/** The box around triangle `o` of `corners`, nine coordinates each: its least and greatest corner. */
function bounds(corners: number[], o: number): [number[], number[]] {
  const at = (q: number, k: number) => corners[9 * o + 3 * q + k];
  return [[0, 1, 2].map((k) => Math.min(at(0, k), at(1, k), at(2, k))), [0, 1, 2].map((k) => Math.max(at(0, k), at(1, k), at(2, k)))];
}
