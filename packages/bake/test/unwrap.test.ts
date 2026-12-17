import type { BatchData } from "@drawcall/merge";
import { expect, test } from "vitest";
import { unwrap } from "../src/unwrap.ts";

// A barrel vault four metres long, a third of a turn of a cylinder lying along z: one chart, which xatlas flattens
// pinned at its farthest corners, a diagonal, and so lays out askew.
const SEGMENTS = 8;
const VAULT = Array.from({ length: SEGMENTS + 1 }, (_, s) => {
  const angle = ((s / SEGMENTS - 0.5) * 2 * Math.PI) / 3;
  return [-2, 2].flatMap((z) => [Math.sin(angle), Math.cos(angle), z]);
}).flat();

test("lays a chart's texel rows level, as edges such as a sill's run, which would staircase askew to them", async () => {
  const position = Float32Array.from(VAULT);
  const count = position.length / 3;
  const batch: BatchData = {
    material: { state: { transparent: false, side: 0 } },
    position,
    normal: Float32Array.from({ length: count * 3 }, (_, i) => (i % 3 === 2 ? 0 : VAULT[i])),
    tangent: null,
    uv: new Float32Array(count * 2),
    color: null,
    materialId: new Uint16Array(count),
    probe: null,
    bakedUv: null,
    bakedBackUv: null,
    baked: null,
    bakedBack: null,
    origin: [0, 0, 0],
    index: Uint32Array.from(Array.from({ length: SEGMENTS }, (_, s) => [2 * s, 2 * s + 1, 2 * s + 3, 2 * s, 2 * s + 3, 2 * s + 2]).flat()),
  };
  const { batches, width, height } = await unwrap([batch], [new Uint8Array(2 * SEGMENTS)], [false], 25, true);
  const { position: p, bakedUv, index } = batches[0].batch;
  if (!bakedUv) throw new Error("no baked map");
  // Along every edge level in the world, the texels change in one direction only.
  let level = 0;
  for (let t = 0; t < index.length; t += 3)
    for (const [a, b] of [
      [index[t], index[t + 1]],
      [index[t + 1], index[t + 2]],
      [index[t + 2], index[t]],
    ]) {
      if (Math.abs(p[3 * a + 1] - p[3 * b + 1]) > 1e-4) continue;
      const du = Math.abs(bakedUv[2 * b] - bakedUv[2 * a]) * (width / 65535);
      const dv = Math.abs(bakedUv[2 * b + 1] - bakedUv[2 * a + 1]) * (height / 65535);
      expect(Math.min(du, dv)).toBeLessThan(0.5);
      level++;
    }
  expect(level).toBe(2 * SEGMENTS);
});
