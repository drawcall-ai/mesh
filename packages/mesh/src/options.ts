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
   * corners for a larger map. Defaults to 50.
   */
  density?: number;
  /**
   * Bake the source's point and spot lights, direct light and two bounces with their shadows, and leave them out of the
   * scene. Defaults to true; false bakes none, and the source may then have none.
   */
  lamps?: boolean;
}

/** A load's `bake` option, checked, every default filled in: what it bakes, which keys its cache entries. */
export function resolveOptions(bake: BakeOptions | undefined): Baking | null {
  if (bake === undefined) return null;
  known("bake", bake, ["unit", "outside", "inside"]);
  const { unit = 1 } = bake;
  positive("bake.unit", unit, "metres per scene unit");
  if ("outside" in bake === "inside" in bake)
    throw new Error("@drawcall/mesh: bake takes outside or inside, one of them: outside for AO, inside for a building's rooms");
  if ("outside" in bake) {
    const options = bake.outside === true ? {} : bake.outside;
    known("bake.outside", options, ["radius", "density"]);
    const { radius = 1, density = 25 } = options;
    positive("bake.outside.radius", radius, "metres");
    positive("bake.outside.density", density, "texels per metre");
    return { unit, density, outside: { radius } };
  }
  const options = bake.inside === true ? {} : bake.inside;
  known("bake.inside", options, ["density", "lamps"]);
  const { density = 50, lamps = true } = options;
  positive("bake.inside.density", density, "texels per metre");
  return { unit, density, inside: { lamps } };
}

/** Fails on a `value` of `name` that is not a positive, finite number of `what`. */
function positive(name: string, value: number, what: string): void {
  if (!(value > 0 && Number.isFinite(value))) throw new Error(`@drawcall/mesh: ${name} must be a positive number of ${what}, got ${value}`);
}

/** Fails on an option of `name` other than `names`, such as a misspelt one. */
function known(name: string, value: unknown, names: string[]): void {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return;
  const unknown = Object.keys(value).find((key) => !names.includes(key));
  if (unknown) throw new Error(`@drawcall/mesh: ${name} has no option "${unknown}"; it takes ${names.join(", ")}`);
}
