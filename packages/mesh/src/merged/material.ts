import type { MapData, SamplerData, StandardData } from "@drawcall/merge";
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
import type { GltfMaterial, GltfSampler, TextureInfo, UvTransform } from "./schema.ts";

// A standard material as the glTF material viewers draw: core metallic-roughness PBR, its occlusion, roughness and
// metalness packed in one texture as glTF packs them, with KHR_texture_transform, KHR_materials_emissive_strength,
// KHR_materials_ior and KHR_materials_specular where it needs them, and its name and userData as the name and extras
// three's GLTFLoader reads them from, what glTF cannot hold written as the nearest it can; and three's samplers as
// glTF's.

const IDENTITY: MapData["transform"] = [1, 0, 0, 0, 1, 0];

// three's filter and wrap constants as WebGL's, which glTF samplers use.
const FILTERS = new Map<number, number>([
  [NearestFilter, 9728],
  [NearestMipmapNearestFilter, 9984],
  [NearestMipmapLinearFilter, 9986],
  [LinearFilter, 9729],
  [LinearMipmapNearestFilter, 9985],
  [LinearMipmapLinearFilter, 9987],
]);
const WRAPS = new Map<number, number>([
  [RepeatWrapping, 10497],
  [ClampToEdgeWrapping, 33071],
  [MirroredRepeatWrapping, 33648],
]);

/** The glTF counterpart of three's constant `value` in `table`. */
function lookup(table: Map<number, number>, value: number): number {
  const constant = table.get(value);
  if (constant === undefined) throw new Error(`@drawcall/mesh: three constant ${value} has no counterpart in glTF`);
  return constant;
}

/** `value` within 0 to 1, the range of glTF's colour and surface factors. */
const unit = (value: number) => Math.min(1, Math.max(0, value));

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

/** `sampler` as a glTF sampler, which has no anisotropy. */
export function gltfSamplerOf({ wrapS, wrapT, magFilter, minFilter }: SamplerData): GltfSampler {
  return {
    magFilter: lookup(FILTERS, magFilter),
    minFilter: lookup(FILTERS, minFilter),
    wrapS: lookup(WRAPS, wrapS),
    wrapT: lookup(WRAPS, wrapT),
  };
}
