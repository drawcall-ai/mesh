import { resolveBaking, type AOOptions, type Baking } from "@drawcall/bake/options";
import type { ReflectionData } from "@drawcall/merge";

export interface InteriorOptions {
  /**
   * Bake the source's point and spot lights into the baked map, direct light and two bounces with their shadows, and
   * leave them out of the scene, which then draws no lights for them. Defaults to true; false bakes none, and the
   * source may then have none.
   */
  lamps?: boolean;
  /**
   * Reflect the rooms, rather than the scene's environment, which is the outside: cubemaps captured at the first frame
   * the interior draws in, one at the centre of each capture's box, each fragment reflecting the box that holds it, or
   * the nearest, projected onto it so that reflections line up with its walls. `true` captures one box, the interior's
   * bounds, which suits a single room; `false` reflects nothing. Defaults to true.
   */
  reflections?: boolean | ReflectionCapture[];
}

/** A reflection capture: a room's box, which it is captured at the centre of and projected onto. */
export interface ReflectionCapture {
  /** The room's [min x, y, z, max x, y, z] in the source's space. */
  box: [number, number, number, number, number, number];
  /** The cubemap's faces' size in texels, a power of two from 16 to 1024: sharper reflections at more memory. Defaults to 128. */
  resolution?: number;
}

/** Captures a load may have, each a texture its interior's materials bind. */
const CAPTURES = 8;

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
  if (Array.isArray(reflections) && !(reflections.length >= 1 && reflections.length <= CAPTURES))
    throw new Error(`@drawcall/mesh: interior.reflections takes 1 to ${CAPTURES} captures, got ${reflections.length}; give the rooms shown most their own`);
  const captures = (reflections === true ? [null] : reflections === false ? [] : reflections).map((capture, i) => {
    if (!capture) return { box: null, resolution: 128 };
    const name = `interior.reflections[${i}]`;
    known(name, capture, ["box", "resolution"]);
    const { box, resolution = 128 } = capture;
    if (!(Array.isArray(box) && box.length === 6 && box.every(Number.isFinite) && [0, 1, 2].every((k) => box[k] < box[k + 3])))
      throw new Error(`@drawcall/mesh: ${name}.box must be [min x, y, z, max x, y, z], each min below its max, got ${JSON.stringify(box)}`);
    if (!(Number.isInteger(Math.log2(resolution)) && resolution >= 16 && resolution <= 1024))
      throw new Error(`@drawcall/mesh: ${name}.resolution must be a power of two from 16 to 1024, got ${resolution}`);
    return { box: [...box], resolution };
  });
  return {
    baking: resolveBaking(ao === true || ao === undefined ? {} : ao, true, lamps),
    reflections: captures.length ? { captures } : null,
  };
}

/** Fails on an option of `name` other than `names`, such as a misspelt one. */
function known(name: string, value: unknown, names: string[]): void {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return;
  const unknown = Object.keys(value).find((key) => !names.includes(key));
  if (unknown) throw new Error(`@drawcall/mesh: ${name} has no option "${unknown}"; it takes ${names.join(", ")}`);
}
