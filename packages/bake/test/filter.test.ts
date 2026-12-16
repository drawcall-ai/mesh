import { expect, test } from "vitest";
import { smoothed } from "../src/spatial.ts";
import { filterMap } from "../src/filter.ts";
import { blurred, mapOf } from "../src/texels.ts";
import { AT, TRACED } from "../src/trace/tracer.ts";

test("GPU filtering preserves chart boundaries, hidden samples and the eight padding rings", async () => {
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error("no WebGPU adapter");
  const device = await adapter.requestDevice();
  try {
    const width = 41,
      height = 13;
    const charts = new Int32Array(width * height).fill(-1);
    const slots: number[] = [];
    for (let y = 2; y < 9; y++) {
      for (let x = 0; x < 20; x++) {
        if (x === 12) continue;
        const i = y * width + x;
        charts[i] = x < 6 ? 0 : x < 12 ? 1 : 2;
        slots.push(i);
      }
    }
    const indices = Uint32Array.from(slots);
    const texels = { width, height, charts, indices, points: new Float32Array(indices.length * 6) };
    const traced = new Float32Array(indices.length * TRACED);
    const slow = Array.from({ length: 9 }, () => new Float32Array(indices.length));
    for (let i = 0; i < indices.length; i++) {
      const t = i * TRACED;
      traced[t] = charts[indices[i]] * 5 + (i % 4);
      traced[t + AT.open] = i % 11 === 0 ? NaN : (i % 7) / 8;
      slow[0][i] = 0.125;
      slow[3][i] = 0.5;
      slow[4][i] = 0.25;
      slow[5][i] = 0.125;
      slow[6][i] = 0.75;
    }
    const reference = [0, 1, 2, 3].map((k) =>
      blurred(
        texels,
        Float32Array.from(indices, (_, i) => (Number.isNaN(traced[TRACED * i + AT.open]) ? NaN : traced[TRACED * i + k])),
        1,
      ),
    );
    reference[0] = reference[0].map((v) => v + 0.125);
    reference[3] = reference[3].map((v) => v * 0.5 + 0.125);
    reference.push(new Float32Array(indices.length).fill(1), new Float32Array(indices.length), new Float32Array(indices.length));
    const expected = mapOf(texels, reference);
    const actual = await filterMap(device, texels, traced, slow);
    if (!actual) throw new Error("GPU path skipped");
    expect(actual.length).toBe(expected.length);
    let error = 0;
    for (let i = 0; i < actual.length; i++) error = Math.max(error, Math.abs(actual[i] - expected[i]));
    expect(error).toBeLessThan(0.00001);
  } finally {
    device.destroy();
  }
});

test("sampling on a grid plane ignores corners with no contribution", () => {
  const points = new Float32Array([0, 0, 0, 0, 0, 1, 0.5, 0, 0, 0, 0, 1]);
  const [values] = smoothed(points, [new Float32Array([1, 1])], 1, 1);
  expect([...values]).toEqual([1, 1]);
});
