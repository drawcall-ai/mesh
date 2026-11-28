import type { Baking } from "@drawcall/bake/options";

/**
 * How a load bakes, every option optional. The source's point and spot lights always bake into a light map, and its
 * reflection probes into cubemaps; `ao` adds ambient occlusion.
 */
export interface BakeOptions {
  /** Metres per scene unit, which every distance and density below is in. Defaults to 1. */
  unit?: number;
  /**
   * Texels per metre of large surfaces in the baked maps: sharper lamp shadows, corners and contact shadows for larger
   * maps. Defaults to 25.
   */
  density?: number;
  /**
   * Bake ambient occlusion, the share of the sky's light that reaches each surface, directly or off the others, which
   * multiplies the scene's environment and ambient and hemisphere lights: `true`, every occluder blocking the sky
   * however far, as a room's walls do but for its windows; or `{ radius }` in metres, beyond which occluders count as
   * part of the scene's environment, for an outside whose environment already holds its surroundings, such as the
   * ground, and darkens only where parts meet.
   */
  ao?: boolean | { radius?: number };
  /** The size of reflection probes' cubemap faces in texels, a power of two from 16 to 256. Defaults to 128. */
  resolution?: number;
}

/** A load's `bake` option, checked, every default filled in: what it bakes, which keys its cache entries. */
export function resolveOptions(bake: BakeOptions = {}): Baking {
  const { unit = 1, density = 25, ao = false, resolution = 128 } = optionsOf("bake", bake, ["unit", "density", "ao", "resolution"]);
  positive("bake.unit", unit, "metres per scene unit");
  positive("bake.density", density, "texels per metre");
  if (!(Number.isInteger(Math.log2(resolution)) && resolution >= 16 && resolution <= 256))
    throw new Error(`@drawcall/mesh: bake.resolution must be a power of two from 16 to 256, got ${JSON.stringify(resolution)}`);
  if (typeof ao === "boolean") return { unit, density, ao: ao ? { radius: null } : null, resolution };
  const { radius = null } = optionsOf("bake.ao", ao, ["radius"]);
  if (radius !== null) positive("bake.ao.radius", radius, "metres");
  return { unit, density, ao: { radius }, resolution };
}

/** Fails on a `value` of `name` that is not a positive, finite number of `what`. */
function positive(name: string, value: unknown, what: string): asserts value is number {
  if (!(typeof value === "number" && value > 0 && Number.isFinite(value)))
    throw new Error(`@drawcall/mesh: ${name} must be a positive number of ${what}, got ${JSON.stringify(value)}`);
}

/** The options `value` of `name` gives, failing on anything but an object of `names`, such as a misspelt option. */
function optionsOf<T extends object>(name: string, value: T, names: string[]): Partial<T> {
  if (typeof value !== "object" || value === null || Array.isArray(value))
    throw new Error(`@drawcall/mesh: ${name} must be ${name === "bake" ? "" : "true, false or "}an object of options, got ${JSON.stringify(value)}`);
  const unknown = Object.keys(value).find((key) => !names.includes(key));
  if (unknown) throw new Error(`@drawcall/mesh: ${name} has no option "${unknown}"; it takes ${names.join(", ")}`);
  return value;
}
