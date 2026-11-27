export interface AOOptions {
  /**
   * How far occluders darken a surface, in the scene's units: AO is the share of a surface point's view, weighted
   * toward its normal, that no occluder blocks within this distance. Defaults to 1, for scenes in metres.
   */
  radius?: number;
  /**
   * AO texels per unit of large surfaces, which sets how sharp contact shadows are on them; triangles no longer than a
   * few texels take their AO at their corners instead. Defaults to 50, 2 cm texels in metres.
   */
  density?: number;
}

/** `options` with every default filled in, checked: what a bake depends on. */
export function resolveAO({ radius = 1, density = 50 }: AOOptions): Required<AOOptions> {
  if (!(radius > 0 && Number.isFinite(radius))) throw new Error(`@drawcall/mesh: the AO radius must be a positive distance, got ${radius}`);
  if (!(density > 0 && Number.isFinite(density))) throw new Error(`@drawcall/mesh: the AO density must be a positive number of texels, got ${density}`);
  return { radius, density };
}
