/**
 * What a bake depends on, resolved: `unit` metres per scene unit, which every distance in metres is turned into scene
 * units by, and the baked map's `density` in texels per metre; then outside, AO within `radius` metres, or inside, sky
 * light through the openings and, with `lamps`, the lamps' light.
 */
export type Baking = { unit: number; density: number } & ({ outside: { radius: number } } | { inside: { lamps: boolean } });
