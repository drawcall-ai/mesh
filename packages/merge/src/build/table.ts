import {
  MeshPhysicalMaterial,
  RED_GREEN_RGTC2_Format,
  RG11_EAC_Format,
  RGFormat,
  TangentSpaceNormalMap,
  Texture,
  type Material,
  type MeshStandardMaterial,
} from "three/webgpu";
import { SLOTS, SRGB, type MapData, type MaterialData, type SamplerData, type Slot } from "../data.ts";

/**
 * A table texture to bake: each channel read from a component of a source texture, or a constant value. Component
 * `"z"` is the z of the unit normal whose x and y the texture's first two components hold, as three rebuilds it.
 */
export interface Recipe {
  srgb: boolean;
  /** The side of the power-of-two square it is baked to, the smallest that holds its sources. */
  size: number;
  /** Whether it has mip levels, as three gives its sources. */
  mipmapped: boolean;
  sampler: SamplerData;
  channels: [Channel, Channel, Channel, Channel];
}

type Channel = { texture: Texture; component: 0 | 1 | 2 | 3 | "z" } | number;

/** Pipeline state a table batch takes from its materials: materials that differ in it draw in batches of their own. */
const STATE = [
  "side",
  "transparent",
  "blending",
  "blendSrc",
  "blendDst",
  "blendEquation",
  "blendSrcAlpha",
  "blendDstAlpha",
  "blendEquationAlpha",
  "premultipliedAlpha",
  "depthTest",
  "depthWrite",
  "depthFunc",
  "colorWrite",
  "alphaToCoverage",
  "polygonOffset",
  "polygonOffsetFactor",
  "polygonOffsetUnits",
  "dithering",
  "fog",
  "toneMapped",
  "blendAlpha",
] as const;

/** The formats of normal maps with two channels, whose z three rebuilds. */
const RG_FORMATS: number[] = [RGFormat, RED_GREEN_RGTC2_Format, RG11_EAC_Format];

/** Maps a table material cannot hold. */
const UNSUPPORTED = ["envMap", "lightMap", "bumpMap", "displacementMap", "alphaMap", "specularIntensityMap", "specularColorMap"] as const;

/** The features of a physical material beyond a standard one's specular reflection, each off at 0. */
const PHYSICAL = ["clearcoat", "sheen", "iridescence", "anisotropy", "transmission", "dispersion", "diffuseRoughness", "retroreflectivity"] as const;

/**
 * Whether `material` goes into the table: a standard material, plain or as nodes, which carry the plain one's flags,
 * or a physical one whose only physical features are its index of refraction and specular intensity and colour, as
 * glTF's KHR_materials_ior and KHR_materials_specular give imported models.
 */
export function inTable(material: Material): material is MeshStandardMaterial {
  if (!("isMeshStandardMaterial" in material)) return false;
  if (!(material instanceof MeshPhysicalMaterial)) return true;
  return PHYSICAL.every((feature) => !material[feature]);
}

/** The pipeline state of a table material, which keys its batch. */
export function stateOf(material: MeshStandardMaterial): Record<string, number | boolean> {
  const state: Record<string, number | boolean> = { alphaTested: material.alphaTest > 0, blendColor: material.blendColor.getHex() };
  for (const key of STATE) {
    const value: unknown = material[key];
    if (typeof value === "number" || typeof value === "boolean") state[key] = value;
  }
  return state;
}

/** Collects table rows and the recipes of their textures, each recipe once. */
export class TableBuilder {
  readonly materials: MaterialData[] = [];
  readonly recipes: Recipe[] = [];
  private readonly rows = new Map<string, number>();
  private readonly recipeKeys = new Map<string, number>();

  /** The material ID of `material` drawn with these shadow flags, added at its first use. */
  idOf(material: MeshStandardMaterial, castShadow: boolean, receiveShadow: boolean): number {
    const key = `${material.uuid} ${castShadow} ${receiveShadow}`;
    let id = this.rows.get(key);
    if (id === undefined) {
      id = this.materials.length;
      if (id > 0xffff)
        throw new Error("@drawcall/mesh: a scene has more than 65536 materials and shadow flags, which material IDs of 16 bits cannot tell apart");
      this.materials.push(this.row(material, castShadow, receiveShadow));
      this.rows.set(key, id);
    }
    return id;
  }

  /**
   * Point every material without a texture in a slot that another uses at a default one of a single colour, white or a
   * flat normal, 4² with one sampler, since one texel holds it: texture arrays then hold the defaults of a colour space
   * in an array of their own.
   */
  fillDefaults(): void {
    for (const slot of SLOTS) {
      if (!this.materials.some((material) => material.maps[slot])) continue;
      const channels: Recipe["channels"] = slot === "normalMap" ? [128 / 255, 128 / 255, 1, 1] : [1, 1, 1, 1];
      const recipe: Recipe = { srgb: SRGB[slot], size: 4, mipmapped: true, sampler: samplerDataOf(new Texture()), channels };
      for (const material of this.materials) material.maps[slot] ??= { texture: this.add(recipe), transform: [1, 0, 0, 0, 1, 0] };
    }
  }

  private row(material: MeshStandardMaterial, castShadow: boolean, receiveShadow: boolean): MaterialData {
    const name = material.name || material.type;
    const fail = (reason: string) => new Error(`@drawcall/mesh: material "${name}" ${reason}`);
    const nodes = Object.entries(material).flatMap(([key, value]) => (key.endsWith("Node") && value != null ? [key] : []));
    if (nodes.length) throw fail(`sets ${nodes.join(", ")}, which a table cannot hold; give it as userData and add the nodes to the merged material`);
    const unsupported = UNSUPPORTED.filter((key) => key in material && Reflect.get(material, key));
    if (unsupported.length) throw fail(`has ${unsupported.join(", ")}, which a table cannot hold`);
    if (material.flatShading || material.wireframe || ("isNodeMaterial" in material && material.lights === false))
      throw fail("uses flat shading, wireframe or no lights, which a table cannot hold");
    if (material.normalMap && material.normalMapType !== TangentSpaceNormalMap) throw fail("has an object-space normal map; only tangent-space ones merge");
    if (material.alphaHash || material.clippingPlanes?.length || material.stencilWrite || material.shadowSide !== null)
      throw fail("uses alpha hashing, clipping planes, stencil writes or a shadow side, which a table cannot hold");
    const maps: MaterialData["maps"] = {};
    const map = (slot: Slot, texture: Texture, channels: Recipe["channels"]) =>
      (maps[slot] = { texture: this.add(this.recipe(SRGB[slot], texture, channels)), transform: transformOf(texture) });
    const rgba = (texture: Texture): Recipe["channels"] => [
      { texture, component: 0 },
      { texture, component: 1 },
      { texture, component: 2 },
      { texture, component: 3 },
    ];
    if (material.map) map("map", checked(material.map, fail), rgba(material.map));
    if (material.normalMap) {
      const normalMap = checked(material.normalMap, fail);
      const channels = rgba(normalMap);
      if (RG_FORMATS.includes(normalMap.format)) channels[2] = { texture: normalMap, component: "z" };
      map("normalMap", normalMap, channels);
    }
    if (material.emissiveMap) map("emissiveMap", checked(material.emissiveMap, fail), rgba(material.emissiveMap));
    // Occlusion from red, roughness from green and metalness from blue, as three reads them, packed into one texture;
    // a missing map leaves its factor as it is.
    const { aoMap, roughnessMap, metalnessMap } = material;
    const first = aoMap ?? roughnessMap ?? metalnessMap;
    if (first) {
      const transform = transformOf(first),
        sampling = JSON.stringify([samplerDataOf(first), mipmappedOf(first)]);
      for (const texture of [aoMap, roughnessMap, metalnessMap])
        if (
          texture &&
          (transformOf(texture).some((v, i) => Math.abs(v - transform[i]) > 1e-6) ||
            JSON.stringify([samplerDataOf(texture), mipmappedOf(texture)]) !== sampling)
        )
          throw fail("transforms or samples its occlusion, roughness and metalness maps differently, which do not pack into one texture");
      const channel = (texture: Texture | null, component: 0 | 1 | 2): Channel => (texture ? { texture: checked(texture, fail), component } : 1);
      map("ormMap", first, [channel(aoMap, 0), channel(roughnessMap, 1), channel(metalnessMap, 2), 1]);
    }
    const intensity = material.emissiveIntensity;
    return {
      name: material.name,
      userData: json(material.userData, fail),
      color: [material.color.r, material.color.g, material.color.b],
      opacity: material.opacity,
      roughness: material.roughness,
      metalness: material.metalness,
      emissive: [material.emissive.r * intensity, material.emissive.g * intensity, material.emissive.b * intensity],
      // Without a normal map of its own, the flat default tilts nothing, as three has no normal map to read.
      normalScale: material.normalMap ? [material.normalScale.x, material.normalScale.y] : [0, 0],
      aoMapIntensity: material.aoMapIntensity,
      // A standard material reflects as a physical one of these.
      ...(material instanceof MeshPhysicalMaterial
        ? {
            ior: material.ior,
            specularIntensity: material.specularIntensity,
            specularColor: [material.specularColor.r, material.specularColor.g, material.specularColor.b],
          }
        : { ior: 1.5, specularIntensity: 1, specularColor: [1, 1, 1] }),
      alphaTest: material.alphaTest,
      castShadow,
      receiveShadow,
      maps,
    };
  }

  private recipe(srgb: boolean, like: Texture, channels: Recipe["channels"]): Recipe {
    const sources = channels.flatMap((channel) => (typeof channel === "number" ? [] : [channel.texture]));
    const mipmapped = sources.some(mipmappedOf);
    // At least a block of 4², which BC7 and ASTC need.
    const size = Math.max(4, 2 ** Math.ceil(Math.log2(Math.max(...sources.map(sizeOf)))));
    return { srgb, size, mipmapped, sampler: samplerDataOf(like), channels };
  }

  private add(recipe: Recipe): number {
    const key = JSON.stringify([
      recipe.srgb,
      recipe.size,
      recipe.mipmapped,
      recipe.sampler,
      // Clones of a texture, such as glTF's per transform, share its image and so its texels; the transform stays per
      // material.
      recipe.channels.map((channel) => {
        if (typeof channel === "number") return channel;
        const { source, colorSpace, flipY, premultiplyAlpha } = channel.texture;
        return [source.uuid, colorSpace, flipY, premultiplyAlpha, channel.component];
      }),
    ]);
    let index = this.recipeKeys.get(key);
    if (index === undefined) {
      index = this.recipes.length;
      this.recipes.push(recipe);
      this.recipeKeys.set(key, index);
    }
    return index;
  }
}

function checked(texture: Texture, fail: (reason: string) => Error): Texture {
  if ("isCubeTexture" in texture || "isDataArrayTexture" in texture || "isData3DTexture" in texture || "isCompressedArrayTexture" in texture)
    throw fail(`has texture "${texture.name}", which is not a 2D texture`);
  if (texture.channel !== 0) throw fail(`reads texture "${texture.name}" from uv channel ${texture.channel}; only the first merges`);
  sizeOf(texture);
  return texture;
}

function sizeOf(texture: Texture): number {
  const image: unknown = texture.image;
  const width = typeof image === "object" && image !== null ? Reflect.get(image, "width") : undefined;
  const height = typeof image === "object" && image !== null ? Reflect.get(image, "height") : undefined;
  if (!(typeof width === "number" && typeof height === "number" && width > 0 && height > 0))
    throw new Error(`@drawcall/mesh: texture "${texture.name}" has no image; the source must resolve once its textures have loaded`);
  return Math.max(width, height);
}

function transformOf(texture: Texture): MapData["transform"] {
  if (texture.matrixAutoUpdate) texture.updateMatrix();
  const e = texture.matrix.elements;
  return [e[0], e[3], e[6], e[1], e[4], e[7]];
}

const samplerDataOf = ({ wrapS, wrapT, magFilter, minFilter, anisotropy }: Texture): SamplerData => ({ wrapS, wrapT, magFilter, minFilter, anisotropy });

/** `value` as JSON keeps it, which `userData` must be to go into the table. */
export function json(value: Record<string, unknown>, fail: (reason: string) => Error): Record<string, unknown> {
  const plain = (v: unknown): boolean =>
    v === null ||
    typeof v === "string" ||
    typeof v === "boolean" ||
    (typeof v === "number" && Number.isFinite(v)) ||
    (Array.isArray(v) && v.every(plain)) ||
    (typeof v === "object" && Object.getPrototypeOf(v) === Object.prototype && Object.values(v).every(plain));
  if (!plain(value)) throw fail("has userData that is not plain JSON, which the table keeps");
  return structuredClone(value);
}

/**
 * Whether three gives `texture` more than one mip level, which it samples whatever the filter: levels of its own, or
 * ones it generates for an uncompressed texture.
 */
const mipmappedOf = (texture: Texture): boolean =>
  texture.mipmaps.length > 0 ? texture.mipmaps.length > 1 : texture.generateMipmaps && !("isCompressedTexture" in texture);
