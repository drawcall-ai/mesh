/**
 * How a load bakes, every option optional. The source's point and spot lights bake into a light map, and its
 * reflection probes into cubemaps; `ao` adds ambient occlusion, and `emissive` what glows to the light map.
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
   * Bake ambient occlusion, the share of the sky's light that reaches each surface, directly or off the others, and the
   * way it comes from, which multiplies the scene's environment and ambient and hemisphere lights: daylight through a
   * room's windows, and contact shadows outside. Defaults to false.
   */
  ao?: boolean;
  /**
   * With `ao`, the reflectance, from 0 to 1, of an endless ground under the scene, which the sky's light that would
   * leave below the horizon meets instead: a scene standing on the ground, such as a building, darkens toward it as
   * the ground blocks the sky and is lit by what the ground reflects, however far the source's own ground reaches. The
   * mean of the ground's linear colour channels, such as 0.15 for grass. Defaults to null, the sky all round, as for a
   * ship in space.
   */
  ground?: number | null;
  /**
   * Bake what glows as area lights: the opaque surfaces' emission lights the others, direct and bounced, into the light
   * map, such as screens and light strips without a lamp of their own. Leave it off where a lamp already gives what
   * glows its light, as a bulb in a glowing shade does. Defaults to false.
   */
  emissive?: boolean;
  /** The size of reflection probes' cubemap faces in texels, a power of two from 16 to 256. Defaults to 128. */
  resolution?: number;
}

/** What a load bakes: its options, every default filled in, which key its cache entries. */
export type Baking = Required<BakeOptions>;

/** A load's `bake` option, checked, as untyped callers may get it wrong, every default filled in. */
export function bakingOf(bake: unknown = {}): Baking {
  checked(bake, ["unit", "density", "ao", "ground", "emissive", "resolution"]);
  const { unit = 1, density = 25, ao = false, ground = null, emissive = false, resolution = 128 } = bake;
  positive("bake.unit", unit, "metres per scene unit");
  positive("bake.density", density, "texels per metre");
  if (!(typeof resolution === "number" && Number.isInteger(Math.log2(resolution)) && resolution >= 16 && resolution <= 256))
    throw new Error(`@drawcall/mesh: bake.resolution must be a power of two from 16 to 256, got ${JSON.stringify(resolution)}`);
  flag("bake.ao", ao);
  if (!(ground === null || (typeof ground === "number" && ground >= 0 && ground <= 1)))
    throw new Error(`@drawcall/mesh: bake.ground must be a reflectance from 0 to 1 or null, got ${JSON.stringify(ground)}`);
  flag("bake.emissive", emissive);
  return { unit, density, ao, ground, emissive, resolution };
}

/** Fails on a `bake` option that is not an object of the options `names`. */
function checked(bake: unknown, names: readonly string[]): asserts bake is Record<string, unknown> {
  if (typeof bake !== "object" || bake === null || Array.isArray(bake))
    throw new Error(`@drawcall/mesh: bake must be an object of options, got ${JSON.stringify(bake)}`);
  const unknown = Object.keys(bake).find((key) => !names.includes(key));
  if (unknown) throw new Error(`@drawcall/mesh: bake has no option "${unknown}"; it takes ${names.join(", ")}`);
}

/** Fails on a `value` of `name` that is not a positive, finite number of `what`. */
function positive(name: string, value: unknown, what: string): asserts value is number {
  if (!(typeof value === "number" && value > 0 && Number.isFinite(value)))
    throw new Error(`@drawcall/mesh: ${name} must be a positive number of ${what}, got ${JSON.stringify(value)}`);
}

/** Fails on a `value` of `name` that is not true or false. */
function flag(name: string, value: unknown): asserts value is boolean {
  if (typeof value !== "boolean") throw new Error(`@drawcall/mesh: ${name} must be true or false, got ${JSON.stringify(value)}`);
}
