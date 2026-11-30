import { SLOTS, type MapData, type SamplerData, type Slot, type StandardData } from "@drawcall/merge";
import {
  ClampToEdgeWrapping,
  LinearFilter,
  LinearMipmapLinearFilter,
  LinearMipmapNearestFilter,
  MirroredRepeatWrapping,
  NearestFilter,
  NearestMipmapLinearFilter,
  NearestMipmapNearestFilter,
  RepeatWrapping,
} from "three/webgpu";
import type { GltfMaterial, GltfSampler, MaterialExtension, TextureInfo, UvTransform } from "./schema.ts";

// A standard material as a glTF material: core metallic-roughness PBR, its occlusion, roughness and metalness packed in
// one texture as glTF packs them, with KHR_texture_transform, KHR_materials_emissive_strength, KHR_materials_ior and
// KHR_materials_specular where it needs them, and its name and userData as the name and extras three's GLTFLoader
// reads them from, what glTF cannot hold written as the nearest it can and kept exactly in DRAWCALL_merged; and three's
// samplers as glTF's. Reading takes only what writing wrote.

const IDENTITY: MapData["transform"] = [1, 0, 0, 0, 1, 0];

// three's filter and wrap constants and WebGL's, which glTF samplers use.
const FILTERS: [number, number][] = [
  [NearestFilter, 9728],
  [NearestMipmapNearestFilter, 9984],
  [NearestMipmapLinearFilter, 9986],
  [LinearFilter, 9729],
  [LinearMipmapNearestFilter, 9985],
  [LinearMipmapLinearFilter, 9987],
];
const WRAPS: [number, number][] = [
  [RepeatWrapping, 10497],
  [ClampToEdgeWrapping, 33071],
  [MirroredRepeatWrapping, 33648],
];

/** The counterpart of `value`, three's constant `from` 0 or glTF's from 1, in `table`. */
function lookup(table: [number, number][], value: number, from: 0 | 1): number {
  const row = table.find((pair) => pair[from] === value);
  if (!row) throw new Error(`@drawcall/mesh: ${from ? "glTF" : "three"} constant ${value} has no counterpart in ${from ? "three" : "glTF"}`);
  return row[1 - from];
}

/** `value` within 0 to 1, the range of glTF's colour and surface factors. */
const unit = (value: number) => Math.min(1, Math.max(0, value));

/**
 * What `material`'s glTF material `json` reads back otherwise, such as a roughness above 1 that brightens a rough map,
 * or a uv transform with shear.
 */
export function approximatedOf(material: StandardData, json: GltfMaterial): Pick<MaterialExtension, "values"> {
  const read = standardOfGltf(json);
  // A +0 that glTF reads back as -0, as three's formula gives an unrotated matrix set by hand, is kept too; JSON keeps
  // no -0.
  const signed = (_: string, v: unknown) => (Object.is(v, -0) ? "-0" : v);
  const same = (a: unknown, b: unknown) => JSON.stringify(a, signed) === JSON.stringify(b, signed);
  const values: NonNullable<MaterialExtension["values"]> = {};
  // Every value but the maps: standardOfGltf gives each one.
  for (const key of Object.keys(read) as (keyof StandardData)[])
    if (key !== "maps" && !same(material[key], read[key])) Object.assign(values, { [key]: material[key] });
  // Slot by slot, as the table and standardOfGltf give the maps in different orders.
  if (SLOTS.some((slot) => !same(material.maps[slot], read.maps[slot]))) values.maps = material.maps;
  return Object.keys(values).length ? { values } : {};
}

/**
 * `material` as a glTF material and the extensions it uses: factors clamped to 0 to 1, the normal scale's x, and the
 * nearest unsheared uv transforms. A texture's offset, rotation and repeats are written as three applies them, which
 * three's GLTFLoader reads back exactly; KHR_texture_transform's order, which scales before it rotates, shows a rotation
 * with unequal or mirrored repeats differently.
 */
export function gltfMaterialOf(material: StandardData): { json: GltfMaterial; extensions: string[] } {
  const extensions = new Set<string>();
  const { maps } = material;
  const info = (map: MapData): TextureInfo => {
    if (map.transform.every((v, i) => v === IDENTITY[i])) return { index: map.texture };
    extensions.add("KHR_texture_transform");
    return { index: map.texture, extensions: { KHR_texture_transform: uvTransformOf(map.transform) } };
  };
  const [x] = material.normalScale;
  const strength = Math.max(1, ...material.emissive);
  const json: GltfMaterial = {
    name: material.name,
    pbrMetallicRoughness: {
      baseColorFactor: [...material.color, material.opacity].map(unit),
      metallicFactor: unit(material.metalness),
      roughnessFactor: unit(material.roughness),
      ...(maps.map && { baseColorTexture: info(maps.map) }),
      ...(maps.ormMap && { metallicRoughnessTexture: info(maps.ormMap) }),
    },
    ...(maps.normalMap && { normalTexture: { ...info(maps.normalMap), scale: x } }),
    ...(maps.ormMap && { occlusionTexture: { ...info(maps.ormMap), strength: unit(material.aoMapIntensity) } }),
    ...(maps.emissiveMap && { emissiveTexture: info(maps.emissiveMap) }),
    emissiveFactor: material.emissive.map((value) => value / strength),
    ...(material.alphaTest > 0 && { alphaMode: "MASK", alphaCutoff: material.alphaTest }),
  };
  const own: NonNullable<GltfMaterial["extensions"]> = {
    ...(strength > 1 && { KHR_materials_emissive_strength: { emissiveStrength: strength } }),
    ...(material.ior !== 1.5 && { KHR_materials_ior: { ior: material.ior } }),
    ...((material.specularIntensity !== 1 || material.specularColor.some((value) => value !== 1)) && {
      KHR_materials_specular: { specularFactor: unit(material.specularIntensity), specularColorFactor: material.specularColor },
    }),
  };
  for (const name of Object.keys(own)) extensions.add(name);
  if (Object.keys(own).length) json.extensions = own;
  if (Object.keys(material.userData).length) json.extras = material.userData;
  return { json, extensions: [...extensions] };
}

/**
 * A uv transform as the offset, rotation and scale three builds a texture's matrix from, its repeats scaling the
 * rotated uvs; one that shears, which three never builds, as the nearest that does not. See `gltfMaterialOf`.
 */
function uvTransformOf([a, b, c, d, e, f]: MapData["transform"]): UvTransform {
  if (b === 0 && d === 0) return { offset: [c, f], rotation: 0, scale: [a, e] };
  const rotation = Math.atan2(b, a);
  return { offset: [c, f], rotation, scale: [Math.hypot(a, b), e * Math.cos(rotation) - d * Math.sin(rotation)] };
}

/** `sampler` as a glTF sampler, its anisotropy, which glTF has none of, in its extras. */
export function gltfSamplerOf({ wrapS, wrapT, magFilter, minFilter, anisotropy }: SamplerData): GltfSampler {
  return {
    magFilter: lookup(FILTERS, magFilter, 0),
    minFilter: lookup(FILTERS, minFilter, 0),
    wrapS: lookup(WRAPS, wrapS, 0),
    wrapT: lookup(WRAPS, wrapT, 0),
    ...(anisotropy !== 1 && { extras: { anisotropy } }),
  };
}

/** The standard material of `json`, as `gltfMaterialOf` wrote it, its normal map's scale on both axes. */
export function standardOfGltf(json: GltfMaterial): StandardData {
  const pbr = json.pbrMetallicRoughness;
  const [r, g, b, opacity] = pbr.baseColorFactor;
  const own = json.extensions;
  const strength = own?.KHR_materials_emissive_strength?.emissiveStrength ?? 1;
  const infos: Partial<Record<Slot, TextureInfo>> = {
    map: pbr.baseColorTexture,
    normalMap: json.normalTexture,
    ormMap: pbr.metallicRoughnessTexture,
    emissiveMap: json.emissiveTexture,
  };
  const maps: StandardData["maps"] = {};
  for (const slot of SLOTS) {
    const info = infos[slot];
    if (info) maps[slot] = { texture: info.index, transform: matrixOf(info.extensions?.KHR_texture_transform) };
  }
  const scale = json.normalTexture?.scale ?? 0;
  const [er, eg, eb] = json.emissiveFactor.map((value) => value * strength);
  const specular = own?.KHR_materials_specular;
  const [sr, sg, sb] = specular?.specularColorFactor ?? [1, 1, 1];
  return {
    name: json.name,
    userData: json.extras ?? {},
    color: [r, g, b],
    opacity,
    roughness: pbr.roughnessFactor,
    metalness: pbr.metallicFactor,
    emissive: [er, eg, eb],
    normalScale: [scale, scale],
    aoMapIntensity: json.occlusionTexture?.strength ?? 1,
    ior: own?.KHR_materials_ior?.ior ?? 1.5,
    specularIntensity: specular?.specularFactor ?? 1,
    specularColor: [sr, sg, sb],
    alphaTest: json.alphaMode === "MASK" ? (json.alphaCutoff ?? 0) : 0,
    maps,
  };
}

/** The uv transform of a KHR_texture_transform `uvTransformOf` gave, as three builds it, or of none. */
function matrixOf({ offset, rotation, scale }: UvTransform = { offset: [0, 0], rotation: 0, scale: [1, 1] }): MapData["transform"] {
  const [cos, sin] = [Math.cos(rotation), Math.sin(rotation)];
  return [scale[0] * cos, scale[0] * sin, offset[0], -scale[1] * sin, scale[1] * cos, offset[1]];
}

/** The sampler of `json`, as `gltfSamplerOf` wrote it. */
export function samplerOfGltf(json: GltfSampler): SamplerData {
  return {
    magFilter: lookup(FILTERS, json.magFilter, 1),
    minFilter: lookup(FILTERS, json.minFilter, 1),
    wrapS: lookup(WRAPS, json.wrapS, 1),
    wrapT: lookup(WRAPS, json.wrapT, 1),
    anisotropy: json.extras?.anisotropy ?? 1,
  };
}
