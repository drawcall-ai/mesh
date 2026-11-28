import type { Baking } from "@drawcall/bake/options";

/**
 * How a load bakes, every option optional. The source's point, spot, hemisphere and ambient lights always bake into a
 * light map, and its reflection probes into cubemaps; `ao` adds ambient occlusion.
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
   * Bake ambient occlusion, which darkens the scene's environment and ambient light where parts meet: `true`, or how
   * far occluders darken a surface, `radius` metres, 1 by default; wider reaches farther, for softer, wider contact
   * shadows.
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
  if (typeof ao === "boolean") return { unit, density, ao: ao ? { radius: 1 } : null, resolution };
  const { radius = 1 } = optionsOf("bake.ao", ao, ["radius"]);
  positive("bake.ao.radius", radius, "metres");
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
