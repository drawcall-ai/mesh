import { expect, test } from "vitest";
import { bakingOf } from "@drawcall/bake/options";

test("resolves the bake option to what keys the cache, failing on options that do not apply by name", () => {
  // Every default filled in, and options given kept.
  expect(bakingOf(undefined)).toEqual({ unit: 1, density: 25, ao: false, ground: null, emissive: false, resolution: 128 });
  expect(bakingOf({ ao: true, ground: 0.15, emissive: true, density: 40, resolution: 64, unit: 0.01 })).toEqual({
    unit: 0.01,
    density: 40,
    ao: true,
    ground: 0.15,
    emissive: true,
    resolution: 64,
  });
  // Options as an untyped caller may misspell or misplace them.
  const mistaken: [object, RegExp][] = [
    [{ unit: 0 }, /bake\.unit must be a positive number of metres per scene unit/],
    [{ density: -1 }, /bake\.density must be a positive number of texels per metre/],
    [{ ao: { radius: 1 } }, /bake\.ao must be true or false/],
    [{ ground: "#6f8050" }, /bake\.ground must be a reflectance from 0 to 1 or null/],
    [{ emissive: 1 }, /bake\.emissive must be true or false/],
    [{ resolution: 100 }, /bake\.resolution must be a power of two from 16 to 256/],
    [{ outside: true }, /bake has no option "outside"/],
  ];
  for (const [bake, error] of mistaken) expect(() => bakingOf(bake)).toThrow(error);
});
