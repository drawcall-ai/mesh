import { resolveBaking, type AOOptions, type Baking } from "@drawcall/bake/options";
import type { ReflectionData } from "@drawcall/merge";

export interface InteriorOptions {
  /**
   * Bake the source's point and spot lights into a lightmap, direct light and one bounce with their shadows, and leave
   * them out of the scene, which then draws no lights for them. Defaults to true; false bakes none, and the source may
   * have none.
   */
  lamps?: boolean;
  /**
   * Reflect the room in a cubemap captured inside it at the first frame it draws in, rather than the scene's environment,
   * which is the outside: `true`, `false`, or options. Defaults to true.
   */
  reflections?: boolean | ReflectionOptions;
}

export interface ReflectionOptions {
  /** The cubemap's faces' size in texels, a power of two: sharper reflections at more memory. Defaults to 256. */
  resolution?: number;
  /** Where the cubemap is captured, in the source's space. Defaults to the centre of the interior's bounds. */
  position?: [number, number, number];
  /**
   * The box reflections are projected onto, which lines them up with its walls, rather than reflecting the room as if it
   * were far away: the room's [min x, y, z, max x, y, z] in the source's space, true for the interior's bounds, which
   * fit a single room, or false. Defaults to true.
   */
  box?: boolean | [number, number, number, number, number, number];
}

/** What a load bakes, which keys its cache entries, and how its interior reflects, which it does at runtime. */
export interface Resolved {
  baking: Baking | null;
  reflections: ReflectionData | null;
}

/** A load's `ao` and `interior` options, checked, every default filled in. */
export function resolveOptions(ao: boolean | AOOptions | undefined, interior: boolean | InteriorOptions | undefined): Resolved {
  known("ao", ao, ["radius", "density"]);
  known("interior", interior, ["lamps", "reflections"]);
  if (!interior) return { baking: ao ? resolveBaking(ao === true ? {} : ao, false, false) : null, reflections: null };
  if (ao === false)
    throw new Error(
      "@drawcall/mesh: an interior bakes AO out through its openings, which shades the light from outside on it: leave ao out, or load the source without interior",
    );
  const { lamps = true, reflections = true } = interior === true ? {} : interior;
  known("interior.reflections", reflections, ["resolution", "position", "box"]);
  const { resolution = 256, position, box = true } = reflections === true || reflections === false ? {} : reflections;
  if (!(Number.isInteger(Math.log2(resolution)) && resolution >= 16 && resolution <= 2048))
    throw new Error(`@drawcall/mesh: interior.reflections.resolution must be a power of two from 16 to 2048, got ${resolution}`);
  if (position && !(position.length === 3 && position.every(Number.isFinite)))
    throw new Error(`@drawcall/mesh: interior.reflections.position must be three finite coordinates, got ${JSON.stringify(position)}`);
  if (Array.isArray(box) && !(box.length === 6 && box.every(Number.isFinite) && [0, 1, 2].every((k) => box[k] < box[k + 3])))
    throw new Error(`@drawcall/mesh: interior.reflections.box must be [min x, y, z, max x, y, z], each min below its max, got ${JSON.stringify(box)}`);
  return {
    baking: resolveBaking(ao === true || ao === undefined ? {} : ao, true, lamps),
    reflections: reflections === false ? null : { resolution, position: position ?? null, box },
  };
}

/** Fails on an option of `name` other than `names`, such as a misspelt one. */
function known(name: string, value: unknown, names: string[]): void {
  if (typeof value !== "object" || value === null) return;
  const unknown = Object.keys(value).find((key) => !names.includes(key));
  if (unknown) throw new Error(`@drawcall/mesh: ${name} has no option "${unknown}"; it takes ${names.join(", ")}`);
}
