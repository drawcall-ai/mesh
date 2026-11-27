import type { Baking } from "@drawcall/bake/options";

/** What to bake over a merged mesh: AO outside, or a building's inside, in a scene of `unit` metres per unit. */
export type BakeOptions = { unit?: number } & ({ outside: true | OutsideOptions } | { inside: true | InsideOptions });

export interface OutsideOptions {
  /** How far occluders darken a surface, in metres: wider reaches farther, for softer, wider contact shadows. Defaults to 1. */
  radius?: number;
  /** Texels per metre of large surfaces in the baked map: sharper contact shadows for a larger map. Defaults to 25. */
  density?: number;
}

export interface InsideOptions {
  /**
   * Texels per metre of large surfaces in the baked map, which holds sky light and lamplight: sharper lamp shadows and
   * corners for a larger map. Defaults to 25.
   */
  density?: number;
  /**
   * Bake the source's point and spot lights, direct light with soft shadows and bounced, and leave them out of the scene.
   * A light's `userData.size`, how far across it is in the scene's units, softens its shadows, 5 cm by default.
   * Defaults to true; false bakes none, and the source may then have none.
   */
  lamps?: boolean;
}

/** A load's `bake` option, checked, every default filled in: what it bakes, which keys its cache entries. */
export function resolveOptions(bake: BakeOptions | undefined): Baking | null {
  if (bake === undefined) return null;
  const { unit = 1 } = optionsOf("bake", bake, ["unit", "outside", "inside"]);
  positive("bake.unit", unit, "metres per scene unit");
  if ("outside" in bake === "inside" in bake)
    throw new Error("@drawcall/mesh: bake takes outside or inside, one of them: outside for AO, inside for a building's rooms");
  if ("outside" in bake) {
    const { radius = 1, density = 25 } = optionsOf("bake.outside", bake.outside, ["radius", "density"]);
    positive("bake.outside.radius", radius, "metres");
    positive("bake.outside.density", density, "texels per metre");
    return { unit, density, outside: { radius } };
  }
  const { density = 25, lamps = true } = optionsOf("bake.inside", bake.inside, ["density", "lamps"]);
  positive("bake.inside.density", density, "texels per metre");
  if (typeof lamps !== "boolean") throw new Error(`@drawcall/mesh: bake.inside.lamps must be true or false, got ${JSON.stringify(lamps)}`);
  return { unit, density, inside: { lamps } };
}

/** Fails on a `value` of `name` that is not a positive, finite number of `what`. */
function positive(name: string, value: unknown, what: string): asserts value is number {
  if (!(typeof value === "number" && value > 0 && Number.isFinite(value)))
    throw new Error(`@drawcall/mesh: ${name} must be a positive number of ${what}, got ${JSON.stringify(value)}`);
}

/** The options `value` of `name` gives, `true` for the defaults, failing on anything but `true` or an object of `names`, such as a misspelt option. */
function optionsOf<T extends object>(name: string, value: true | T, names: string[]): Partial<T> {
  if (value === true) return {};
  if (typeof value !== "object" || value === null || Array.isArray(value))
    throw new Error(`@drawcall/mesh: ${name} must be ${name === "bake" ? "" : "true or "}an object of options, got ${JSON.stringify(value)}`);
  const unknown = Object.keys(value).find((key) => !names.includes(key));
  if (unknown) throw new Error(`@drawcall/mesh: ${name} has no option "${unknown}"; it takes ${names.join(", ")}`);
  return value;
}
