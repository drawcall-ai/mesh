import { expect, test } from "vitest";
import { resolveOptions } from "../src/options.ts";

test("resolves load options to what keys the cache, failing on options that do not apply by name", () => {
  expect(resolveOptions(undefined, undefined)).toEqual({ baking: null, reflections: null });
  // Options that bake the same key the same entries.
  expect(resolveOptions(true, undefined)).toEqual(resolveOptions({ radius: 1, density: 50 }, undefined));
  expect(resolveOptions(undefined, true)).toEqual({
    baking: { radius: 1, density: 50, interior: true, lamps: true },
    reflections: { captures: [{ box: null, resolution: 128 }] },
  });
  expect(resolveOptions(undefined, { lamps: false, reflections: [{ box: [0, 0, 0, 4, 3, 5], resolution: 256 }] })).toEqual({
    baking: { radius: 1, density: 50, interior: true, lamps: false },
    reflections: { captures: [{ box: [0, 0, 0, 4, 3, 5], resolution: 256 }] },
  });
  expect(resolveOptions(undefined, { reflections: false }).reflections).toBeNull();
  for (const [ao, interior, error] of [
    [{ radius: 0 }, undefined, /ao\.radius must be a positive distance/],
    [{ radius: 2 }, true, /ao\.radius .* leave radius out/],
    [false, true, /leave ao out/],
    [{ density: 50, radios: 1 }, undefined, /ao has no option "radios"/],
    [undefined, { lamp: false }, /interior has no option "lamp"/],
    [undefined, { reflections: [] }, /takes 1 to 8 captures/],
    [undefined, { reflections: [{ box: [0, 0, 0, 4, 3] }] }, /reflections\[0\]\.box must be/],
    [undefined, { reflections: [{ box: [0, 0, 0, 4, 3, 5], resolution: 300 }] }, /reflections\[0\]\.resolution must be a power of two/],
  ] as const)
    expect(() => resolveOptions(ao as never, interior as never)).toThrow(error);
});
