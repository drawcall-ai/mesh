import { TangentSpaceNormalMap, Texture, type Material, type MeshStandardMaterial } from "three/webgpu";
import { SRGB, type MapData, type MaterialData, type SamplerData, type Slot } from "../merged.js";

/** A table texture to bake: each channel read from a component of a source texture, or a constant byte value. */
export interface Recipe {
  srgb: boolean;
  /** The side of the power-of-two square it is baked to, the smallest that holds its sources. */
  size: number;
  sampler: SamplerData;
  channels: [Channel, Channel, Channel, Channel];
}

export type Channel = { texture: Texture; component: 0 | 1 | 2 | 3 } | number;

/** Pipeline state a table batch takes from its materials: materials that differ in it draw in batches of their own. */
const STATE = [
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
  "forceSinglePass",
] as const;

/** Maps a table material cannot hold. */
const UNSUPPORTED = ["envMap", "lightMap", "bumpMap", "displacementMap", "alphaMap"] as const;

/** Whether `material` goes into the table: a standard material, plain or as nodes without nodes of its own. */
export function isTable(material: Material): material is MeshStandardMaterial {
  const flags = material as Material & Record<string, unknown>;
  return (
    (flags.isMeshStandardMaterial === true || flags.isMeshStandardNodeMaterial === true) && !flags.isMeshPhysicalMaterial && !flags.isMeshPhysicalNodeMaterial
  );
}

/** The pipeline state of a table material, which keys its batch. */
export function stateOf(material: MeshStandardMaterial): Record<string, number | boolean> {
  const state: Record<string, number | boolean> = { alphaTested: material.alphaTest > 0 };
  for (const key of STATE) {
    const value: unknown = material[key];
    if (typeof value === "number" || typeof value === "boolean") state[key] = value;
  }
  return state;
}

/** Collects table entries and the recipes of their textures, each recipe once. */
export class Table {
  readonly materials: MaterialData[] = [];
  readonly recipes: Recipe[] = [];
  private readonly entries = new Map<string, number>();
  private readonly recipeKeys = new Map<string, number>();

  /** The material ID of `material` drawn with these shadow flags, added at its first use. */
  idOf(material: MeshStandardMaterial, castShadow: boolean, receiveShadow: boolean): number {
    const key = `${material.uuid} ${castShadow} ${receiveShadow}`;
    let id = this.entries.get(key);
    if (id === undefined) {
      id = this.materials.length;
      this.materials.push(this.entry(material, castShadow, receiveShadow));
      this.entries.set(key, id);
    }
    return id;
  }

  /**
   * Point every material without a texture in a slot that another uses at a default one, sized and sampled as a
   * texture of the slot's colour space, which so shares its texture array: white, or a flat normal.
   */
  fillDefaults(): void {
    const slots = new Set(this.materials.flatMap((material) => Object.keys(material.maps) as Slot[]));
    for (const slot of slots) {
      const like = this.recipes.find((recipe) => recipe.srgb === SRGB[slot]);
      if (!like) throw new Error(`CachedMergedMeshLoader: slot ${slot} has a material but no recipe`);
      const value = slot === "normalMap" ? [128 / 255, 128 / 255, 1, 1] : [1, 1, 1, 1];
      const recipe: Recipe = { srgb: SRGB[slot], size: like.size, sampler: like.sampler, channels: value as Recipe["channels"] };
      for (const material of this.materials) material.maps[slot] ??= { texture: this.add(recipe), transform: [1, 0, 0, 0, 1, 0] };
    }
  }

  private entry(material: MeshStandardMaterial, castShadow: boolean, receiveShadow: boolean): MaterialData {
    const name = material.name || material.type;
    const fail = (reason: string) => new Error(`CachedMergedMeshLoader: material "${name}" ${reason}`);
    const record = material as MeshStandardMaterial & Record<string, unknown>;
    const nodes = Object.keys(record).filter((key) => key.endsWith("Node") && record[key] != null);
    if (nodes.length) throw fail(`sets ${nodes.join(", ")}, which a table cannot hold; give it as userData and add the nodes to the merged material`);
    const unsupported = UNSUPPORTED.filter((key) => material[key]);
    if (unsupported.length) throw fail(`has ${unsupported.join(", ")}, which a table cannot hold`);
    if (material.flatShading || material.wireframe) throw fail("uses flat shading or wireframe, which a table cannot hold");
    if (material.normalMap && material.normalMapType !== TangentSpaceNormalMap) throw fail("has an object-space normal map; only tangent-space ones merge");
    const maps: MaterialData["maps"] = {};
    const map = (slot: Slot, texture: Texture, channels: Recipe["channels"]) =>
      (maps[slot] = { texture: this.add(this.recipe(SRGB[slot], texture, channels)), transform: transformOf(texture) });
    const rgba = (texture: Texture): Recipe["channels"] => [0, 1, 2, 3].map((component) => ({ texture, component })) as Recipe["channels"];
    if (material.map) map("map", checked(material.map, fail), rgba(material.map));
    if (material.normalMap) map("normalMap", checked(material.normalMap, fail), rgba(material.normalMap));
    if (material.emissiveMap) map("emissiveMap", checked(material.emissiveMap, fail), rgba(material.emissiveMap));
    // Occlusion from red, roughness from green and metalness from blue, as three reads them, packed into one texture;
    // a missing map leaves its factor as it is.
    const orm = [material.aoMap, material.roughnessMap, material.metalnessMap];
    const first = orm.find((texture) => texture);
    if (first) {
      const transform = transformOf(first);
      if (orm.some((texture) => texture && transformOf(texture).some((v, i) => Math.abs(v - transform[i]) > 1e-6)))
        throw fail("transforms its occlusion, roughness and metalness maps differently, which do not pack into one texture");
      const channels = orm.map((texture, component) => (texture ? { texture: checked(texture, fail), component } : 1)) as Channel[];
      map("ormMap", first, [...channels, 1] as Recipe["channels"]);
    }
    return {
      name: material.name,
      userData: JSON.parse(JSON.stringify(material.userData)),
      color: material.color.toArray() as [number, number, number],
      opacity: material.opacity,
      roughness: material.roughness,
      metalness: material.metalness,
      emissive: material.emissive.clone().multiplyScalar(material.emissiveIntensity).toArray() as [number, number, number],
      normalScale: material.normalScale.toArray() as [number, number],
      aoMapIntensity: material.aoMapIntensity,
      alphaTest: material.alphaTest,
      castShadow,
      receiveShadow,
      maps,
    };
  }

  private recipe(srgb: boolean, like: Texture, channels: Recipe["channels"]): Recipe {
    const sides = channels.flatMap((channel) => (typeof channel === "number" ? [] : [sizeOf(channel.texture)]));
    return { srgb, size: 2 ** Math.ceil(Math.log2(Math.max(...sides))), sampler: samplerOf(like), channels };
  }

  private add(recipe: Recipe): number {
    const key = JSON.stringify([
      recipe.srgb,
      recipe.size,
      recipe.sampler,
      recipe.channels.map((channel) => (typeof channel === "number" ? channel : [channel.texture.uuid, channel.component])),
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
  const flags = texture as Texture & Record<string, unknown>;
  if (flags.isCubeTexture || flags.isDataArrayTexture || flags.isData3DTexture || flags.isCompressedArrayTexture)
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
    throw new Error(`CachedMergedMeshLoader: texture "${texture.name}" has no image; the source must resolve once its textures have loaded`);
  return Math.max(width, height);
}

function transformOf(texture: Texture): MapData["transform"] {
  if (texture.matrixAutoUpdate) texture.updateMatrix();
  const e = texture.matrix.elements;
  return [e[0], e[3], e[6], e[1], e[4], e[7]];
}

const samplerOf = ({ wrapS, wrapT, magFilter, minFilter, anisotropy }: Texture): SamplerData => ({ wrapS, wrapT, magFilter, minFilter, anisotropy });
