import { expect, test } from "vitest";
import { blurred } from "../src/texels.ts";

test("blurs light that changes steadily to itself, up to the edge of its chart, such as a wall's contact shadow under a sill", () => {
  // One chart six texels wide and three high, each row ramping from dark at its left edge to light, and a texel of
  // another chart beyond each row's end.
  const [width, height] = [7, 3];
  const indices = Uint32Array.from({ length: 18 }, (_, i) => Math.floor(i / 6) * width + (i % 6));
  const charts = Int32Array.from({ length: width * height }, (_, t) => (t % width < 6 ? 0 : 1));
  const ramp = Float32Array.from({ length: 18 }, (_, i) => 0.1 * (i % 6));
  const texels = { width, height, indices, charts, points: new Float32Array(18 * 6), surfaces: new Uint32Array(18) };
  expect([...blurred(texels, ramp, 1)].map((v) => v.toFixed(5))).toEqual([...ramp].map((v) => v.toFixed(5)));
});
