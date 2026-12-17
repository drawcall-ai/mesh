import { expect, test } from "vitest";
import { smoothed } from "../src/spatial.ts";

test("sampling on a grid plane ignores corners with no contribution", () => {
  const points = new Float32Array([0, 0, 0, 0, 0, 1, 0.5, 0, 0, 0, 0, 1]);
  const [values] = smoothed(points, new Uint32Array(2), [new Float32Array([1, 1])], 1, 1);
  expect([...values]).toEqual([1, 1]);
});

test("smooths each surface apart from others beside it, such as two rooms' floors either side of a wall", () => {
  // Two rows of floor points facing up, 5 cm apart across a gap, one lit and one dark, both within a cell of 1.
  const row = (x0: number) => Array.from({ length: 10 }, (_, i) => [x0 + i * 0.05, 0, 0, 0, 1, 0]).flat();
  const points = new Float32Array([...row(-0.5), ...row(0.05)]);
  const surfaces = Uint32Array.from({ length: 20 }, (_, i) => (i < 10 ? 0 : 1));
  const [values] = smoothed(points, surfaces, [Float32Array.from({ length: 20 }, (_, i) => (i < 10 ? 1 : 0))], 1, 0.1);
  expect([...values]).toEqual([...Array(10).fill(1), ...Array(10).fill(0)]);
});
