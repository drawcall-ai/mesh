import { MeshPhysicalMaterial, RED_GREEN_RGTC2_Format, RG11_EAC_Format, RGFormat, Texture, type MeshStandardMaterial } from "three/webgpu";
import { SRGB, type MaterialData, type SamplerData, type Slot } from "../data.ts";
import { mipmappedOf, samplerDataOf, transformOf } from "../textures.ts";
import { nodesOf, unstorable } from "../unstorable.ts";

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
  "shadowSide",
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

/**
 * The pipeline state of a table material, which keys its batch, with the slots it has a texture in as `maps`, a bit per
 * slot of `SLOTS`: a batch samples only the slots its materials have, so that plain materials draw without sampling.
 */
export function stateOf(material: MeshStandardMaterial): Record<string, number | boolean> {
  const textured = [material.map, material.normalMap, material.aoMap ?? material.roughnessMap ?? material.metalnessMap, material.emissiveMap];
  const maps = textured.reduce((bits, texture, slot) => (texture ? bits | (1 << slot) : bits), 0);
  const state: Record<string, number | boolean> = { alphaTested: material.alphaTest > 0, blendColor: material.blendColor.getHex(), maps };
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

  private row(material: MeshStandardMaterial, castShadow: boolean, receiveShadow: boolean): MaterialData {
    const reason = unstorable(material);
    if (reason) throw new Error(`@drawcall/mesh: ${reason}${nodesOf(material).length ? "; give it as userData and add the nodes to the merged material" : ""}`);
    const maps: MaterialData["maps"] = {};
    const map = (slot: Slot, texture: Texture, channels: Recipe["channels"]) =>
      (maps[slot] = { texture: this.add(this.recipe(SRGB[slot], texture, channels)), transform: transformOf(texture) });
    const rgba = (texture: Texture): Recipe["channels"] => [
      { texture, component: 0 },
      { texture, component: 1 },
      { texture, component: 2 },
      { texture, component: 3 },
    ];
    if (material.map) map("map", material.map, rgba(material.map));
    if (material.normalMap) {
      const { normalMap } = material;
      const channels = rgba(normalMap);
      if (RG_FORMATS.includes(normalMap.format)) channels[2] = { texture: normalMap, component: "z" };
      map("normalMap", normalMap, channels);
    }
    if (material.emissiveMap) map("emissiveMap", material.emissiveMap, rgba(material.emissiveMap));
    // Occlusion from red, roughness from green and metalness from blue, as three and glTF read them, packed into one
    // texture, whose transform and sampling they share; a missing map leaves its factor as it is.
    const { aoMap, roughnessMap, metalnessMap } = material;
    const first = aoMap ?? roughnessMap ?? metalnessMap;
    const channel = (texture: Texture | null, component: 0 | 1 | 2): Channel => (texture ? { texture, component } : 1);
    if (first) map("ormMap", first, [channel(aoMap, 0), channel(roughnessMap, 1), channel(metalnessMap, 2), 1]);
    const intensity = material.emissiveIntensity;
    return {
      name: material.name,
      userData: structuredClone(material.userData),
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

function sizeOf(texture: Texture): number {
  const image: unknown = texture.image;
  const width = typeof image === "object" && image !== null ? Reflect.get(image, "width") : undefined;
  const height = typeof image === "object" && image !== null ? Reflect.get(image, "height") : undefined;
  if (!(typeof width === "number" && typeof height === "number" && width > 0 && height > 0))
    throw new Error(`@drawcall/mesh: texture "${texture.name}" has no image; the source must resolve once its textures have loaded`);
  return Math.max(width, height);
}
