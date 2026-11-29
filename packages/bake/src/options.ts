/**
 * What a bake depends on, resolved: `unit` metres per scene unit, which every distance in metres is turned into scene
 * units by; the baked maps' `density` in texels per metre; whether to bake AO, and what glows as area lights; and the
 * reflection probes' `resolution`, the size of their cubemaps' faces in texels.
 */
export type Baking = {
  unit: number;
  density: number;
  ao: boolean;
  emissive: boolean;
  resolution: number;
};
