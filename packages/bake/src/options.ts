/**
 * What a bake depends on, resolved: `unit` metres per scene unit, which every distance in metres is turned into scene
 * units by; the baked maps' `density` in texels per metre; AO, its occluders within `ao.radius` metres or, null, at any
 * distance, or no AO; and the reflection probes' `resolution`, the size of their cubemaps' faces in texels.
 */
export type Baking = {
  unit: number;
  density: number;
  ao: { radius: number | null } | null;
  resolution: number;
};
