/**
 * How a load bakes, every option optional. The source's point and spot lights bake into a light map, unless `light` is
 * false, and its reflection probes into cubemaps; `ao` adds ambient occlusion, and `emissive` what glows to the light
 * map.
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
   * Hold the light of the lamps and of what glows in a light map, where any sheds light. False holds none, saving its 4
   * bytes a texel where little of that light falls, such as on a house's outside with lamps only in its rooms: the
   * surfaces still shadow and bounce it. Defaults to true.
   */
  light?: boolean;
  /**
   * Bake what glows as area lights: the opaque surfaces' emission lights the others, direct and bounced, into the light
   * map, such as screens and light strips without a lamp of their own. Leave it off where a lamp already gives what
   * glows its light, as a bulb in a glowing shade does. Defaults to false.
   */
  emissive?: boolean;
  /** The size of reflection probes' cubemap faces in texels, a power of two from 16 to 256. Defaults to 128. */
  resolution?: number;
}

/**
 * How a part of a load holds what the load bakes over it, in place of the load's options of these names, set as its
 * root's `userData.bake`, or a single object's. Its `density` sets how coarse its baked map is; the size of lamps
 * and how far contact shadows reach follow the load's.
 */
export type PartBakeOptions = Pick<BakeOptions, "density" | "ao" | "light">;

/** What a part holds: its options, the load's in place of those it leaves out. */
export type PartBaking = Required<PartBakeOptions>;

/** What a load bakes: its options, every default filled in, which key its cache entries. */
export type Baking = Required<BakeOptions>;

/** A load's `bake` option, checked, as untyped callers may get it wrong, every default filled in. */
export function bakingOf(bake: unknown = {}): Baking {
  const name = "bake";
  checked(name, bake, ["unit", "density", "ao", "light", "emissive", "resolution"]);
  const { unit = 1, density = 25, ao = false, light = true, emissive = false, resolution = 128 } = bake;
  positive(`${name}.unit`, unit, "metres per scene unit");
  positive(`${name}.density`, density, "texels per metre");
  if (!(typeof resolution === "number" && Number.isInteger(Math.log2(resolution)) && resolution >= 16 && resolution <= 256))
    throw new Error(`@drawcall/mesh: ${name}.resolution must be a power of two from 16 to 256, got ${JSON.stringify(resolution)}`);
  flag(`${name}.ao`, ao);
  flag(`${name}.light`, light);
  flag(`${name}.emissive`, emissive);
  return { unit, density, ao, light, emissive, resolution };
}

/** What a part holds, by `bake`, its `PartBakeOptions`, named `name` in errors, checked, over `baking`, the load's. */
export function partBakingOf(baking: Baking, name: string, bake: unknown = {}): PartBaking {
  checked(name, bake, ["density", "ao", "light"]);
  const { density = baking.density, ao = baking.ao, light = baking.light } = bake;
  positive(`${name}.density`, density, "texels per metre");
  flag(`${name}.ao`, ao);
  flag(`${name}.light`, light);
  return { density, ao, light };
}

/** Fails on options `bake` of `name` that are not an object of the options `names`. */
function checked(name: string, bake: unknown, names: readonly string[]): asserts bake is Record<string, unknown> {
  if (typeof bake !== "object" || bake === null || Array.isArray(bake))
    throw new Error(`@drawcall/mesh: ${name} must be an object of options, got ${JSON.stringify(bake)}`);
  const unknown = Object.keys(bake).find((key) => !names.includes(key));
  if (unknown) throw new Error(`@drawcall/mesh: ${name} has no option "${unknown}"; it takes ${names.join(", ")}`);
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
