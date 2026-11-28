import { expect, test } from "vitest";
import { resolveOptions, type BakeOptions } from "../src/options.ts";

test("resolves the bake option to what keys the cache, failing on options that do not apply by name", () => {
  // Options that bake the same key the same entries.
  expect(resolveOptions(undefined)).toEqual({ unit: 1, density: 25, ao: null, resolution: 128 });
  expect(resolveOptions({ ao: true })).toEqual(resolveOptions({ unit: 1, density: 25, ao: {}, resolution: 128 }));
  expect(resolveOptions({ ao: true }).ao).toEqual({ radius: null });
  expect(resolveOptions({ ao: false, unit: 0.01 })).toEqual({ unit: 0.01, density: 25, ao: null, resolution: 128 });
  expect(resolveOptions({ ao: { radius: 2 }, density: 40, resolution: 64 })).toEqual({ unit: 1, density: 40, ao: { radius: 2 }, resolution: 64 });
  // Options as an untyped caller may misspell or misplace them.
  const mistaken: [object, RegExp][] = [
    [{ unit: 0 }, /bake\.unit must be a positive number of metres per scene unit/],
    [{ density: -1 }, /bake\.density must be a positive number of texels per metre/],
    [{ ao: { radius: -1 } }, /bake\.ao\.radius must be a positive number of metres/],
    [{ ao: { radios: 1 } }, /bake\.ao has no option "radios"/],
    [{ ao: 1 }, /bake\.ao must be true, false or an object of options, got 1/],
    [{ resolution: 100 }, /bake\.resolution must be a power of two from 16 to 256/],
    [{ outside: true }, /bake has no option "outside"/],
  ];
  for (const [bake, error] of mistaken) expect(() => resolveOptions(bake as BakeOptions)).toThrow(error);
});
