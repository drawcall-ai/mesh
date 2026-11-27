export interface AOOptions {
  /**
   * How far occluders darken a surface outside, in the scene's units: AO is the share of a surface point's view,
   * weighted toward its normal, that no occluder blocks within this distance. Defaults to 1, for scenes in metres. An
   * interior's AO has no such reach: it is the share that leaves through its openings.
   */
  radius?: number;
  /**
   * Texels per unit of large surfaces, which sets how sharp contact shadows and lamps' light are on them; triangles no
   * longer than a few texels take theirs at their corners instead. Defaults to 50, 2 cm texels in metres.
   */
  density?: number;
}

/** What a bake depends on: AO within `radius`, or for an `interior` out through its openings, and its lamps lit. */
export type Baking = {
  radius: number;
  density: number;
  interior: boolean;
  lamps: boolean;
};

/** `options` of a load with `interior` and `lamps` resolved, every default filled in and checked. */
export function resolveBaking({ radius, density = 50 }: AOOptions, interior: boolean, lamps: boolean): Baking {
  if (interior && radius !== undefined)
    throw new Error("@drawcall/mesh: ao.radius sets how far AO reaches outside; an interior's AO reaches out through its openings: leave radius out");
  radius ??= 1;
  if (!(radius > 0 && Number.isFinite(radius))) throw new Error(`@drawcall/mesh: ao.radius must be a positive distance, got ${radius}`);
  if (!(density > 0 && Number.isFinite(density))) throw new Error(`@drawcall/mesh: ao.density must be a positive number of texels per unit, got ${density}`);
  return { radius, density, interior, lamps };
}
