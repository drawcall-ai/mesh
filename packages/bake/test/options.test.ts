import { expect, test } from "vitest";
import { bakingOf, partBakingOf } from "@drawcall/bake/options";

test("resolves the bake option to what keys the cache, failing on options that do not apply by name", () => {
  // Every default filled in, and options given kept.
  expect(bakingOf(undefined)).toEqual({ unit: 1, density: 25, ao: false, light: true, emissive: false, resolution: 128 });
  expect(bakingOf({ ao: true, light: false, emissive: true, density: 40, resolution: 64, unit: 0.01 })).toEqual({
    unit: 0.01,
    density: 40,
    ao: true,
    light: false,
    emissive: true,
    resolution: 64,
  });
  // Options as an untyped caller may misspell or misplace them.
  const mistaken: [object, RegExp][] = [
    [{ unit: 0 }, /bake\.unit must be a positive number of metres per scene unit/],
    [{ density: -1 }, /bake\.density must be a positive number of texels per metre/],
    [{ ao: { radius: 1 } }, /bake\.ao must be true or false/],
    [{ emissive: 1 }, /bake\.emissive must be true or false/],
    [{ resolution: 100 }, /bake\.resolution must be a power of two from 16 to 256/],
    [{ outside: true }, /bake has no option "outside"/],
  ];
  for (const [bake, error] of mistaken) expect(() => bakingOf(bake)).toThrow(error);
});

test("resolves a part's userData.bake over the load's bake option, failing on options the load alone sets", () => {
  const baking = bakingOf({ ao: true, unit: 0.01 });
  expect(partBakingOf(baking, "part 0's userData.bake", undefined)).toEqual({ density: 25, ao: true, light: true });
  expect(partBakingOf(baking, "part 0's userData.bake", { light: false, density: 10 })).toEqual({ density: 10, ao: true, light: false });
  const mistaken: [unknown, RegExp][] = [
    [{ emissive: true }, /part 1's userData\.bake has no option "emissive"; it takes density, ao, light/],
    [{ ao: null }, /part 1's userData\.bake\.ao must be true or false/],
    [{ density: 0 }, /part 1's userData\.bake\.density must be a positive number/],
    [true, /part 1's userData\.bake must be an object of options/],
  ];
  for (const [bake, error] of mistaken) expect(() => partBakingOf(baking, "part 1's userData.bake", bake)).toThrow(error);
});
