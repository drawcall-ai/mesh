import { expect, test } from "vitest";
import { resolveOptions, type BakeOptions } from "../src/options.ts";

test("resolves the bake option to what keys the cache, failing on options that do not apply by name", () => {
  expect(resolveOptions(undefined)).toBeNull();
  // Options that bake the same key the same entries.
  expect(resolveOptions({ outside: true })).toEqual(resolveOptions({ unit: 1, outside: { radius: 1, density: 25 } }));
  expect(resolveOptions({ unit: 0.01, inside: true })).toEqual({ unit: 0.01, density: 25, inside: { lamps: true } });
  expect(resolveOptions({ inside: { lamps: false, density: 40 } })).toEqual({ unit: 1, density: 40, inside: { lamps: false } });
  // Options as an untyped caller may misspell or misplace them.
  const mistaken: [object, RegExp][] = [
    [{}, /outside or inside, one of them/],
    [{ outside: true, inside: true }, /outside or inside, one of them/],
    [{ unit: 0, outside: true }, /bake\.unit must be a positive number of metres per scene unit/],
    [{ outside: { radius: -1 } }, /bake\.outside\.radius must be a positive number of metres/],
    [{ outside: { radios: 1 } }, /bake\.outside has no option "radios"/],
    [{ inside: { radius: 1 } }, /bake\.inside has no option "radius"/],
    [{ outside: false }, /bake\.outside must be true or an object of options, got false/],
    [{ inside: { lamps: "yes" } }, /bake\.inside\.lamps must be true or false/],
  ];
  for (const [bake, error] of mistaken) expect(() => resolveOptions(bake as BakeOptions)).toThrow(error);
});
