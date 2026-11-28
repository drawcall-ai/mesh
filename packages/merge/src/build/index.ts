import {
  ClampToEdgeWrapping,
  DataUtils,
  LinearFilter,
  LinearMipmapLinearFilter,
  Texture,
  type Material,
  type MaterialJSON,
  type Object3D,
  type WebGPURenderer,
} from "three/webgpu";
import { channelsOf, type BakeInput, type Baked, type BakedMap, type BakedData, type BatchData, type LightMap, type TextureImage } from "../data.ts";
import { draw } from "./draw.ts";
import { albedoOf, coverageOf } from "./coverage.ts";
import { BatchBuilder } from "./batch.ts";
import { TableBuilder, inTable, json, stateOf } from "./table.ts";
import { partsOf } from "./parts.ts";

export { capture } from "./capture.ts";

/**
 * Bakes over merged batches into a map and their vertices, returning them unwrapped into the map or with their values,
 * or null where there is nothing to bake.
 */
export type Bake = (input: BakeInput) => Promise<{ batches: BatchData[]; baked: BakedMap } | null>;

/**
 * Merge `object`'s meshes into batches in world space: one per pipeline state of the table's materials, which hold
 * their factors and textures in the table, and one per material kept as it is; with `bake`, also baked maps of its
 * lights and AO. Its reflection probes are placed, for `capture` to capture. `renderer` bakes the table's textures,
 * which a `BlockEncoder` then compresses for the GPU that draws them.
 */
export async function build(object: Object3D, renderer: WebGPURenderer, bake?: Bake): Promise<BakedData> {
  const { parts, lights, probes } = partsOf(object);
  if (lights.length && !bake) throw new Error("@drawcall/mesh: the source has lights, which only a bake takes");
  if (!parts.length) throw new Error("@drawcall/mesh: the source has no visible meshes");
  const table = new TableBuilder();
  const batches = new Map<string, BatchBuilder>();
  const batch = (key: string, make: () => BatchBuilder) => {
    let found = batches.get(key);
    if (!found) batches.set(key, (found = make()));
    return found;
  };
  for (const part of parts) {
    const { material, castShadow, receiveShadow } = part;
    if (inTable(material)) {
      const state = stateOf(material);
      // three lights a normal map by a geometry's tangents where it has them: such parts draw in a batch that keeps
      // them.
      const tangents = material.normalMap !== null && part.geometry.getAttribute("tangent") !== undefined;
      batch(`table ${JSON.stringify(state)} ${tangents}`, () => new BatchBuilder({ state }, tangents)).add(
        part,
        table.idOf(material, castShadow, receiveShadow),
      );
    } else {
      const kept = () => ({ kept: keptJSON(material, part.name, batches.size), castShadow, receiveShadow });
      batch(`kept ${material.uuid} ${castShadow} ${receiveShadow}`, () => new BatchBuilder(kept(), false)).add(part, 0);
    }
  }
  const built = [...batches.values()].map((builder) => builder.build());
  const images: TextureImage[] = [];
  for (const recipe of table.recipes) {
    const { srgb, size, mipmapped, sampler } = recipe;
    const sources = recipe.channels.flatMap((channel) => (typeof channel === "number" ? [] : [channel.texture]));
    // Unnamed sources by their size, so that an error about the texture can still be traced to them.
    const names = sources.map(({ name, image }) => name || `an unnamed ${Reflect.get(Object(image), "width")}x${Reflect.get(Object(image), "height")} texture`);
    const name = [...new Set(names)].join(", ") || "a default";
    const pixels = await draw(renderer, recipe);
    let opaque = true;
    for (let i = 3; i < pixels.length && opaque; i += 4) opaque = pixels[i] === 255;
    images.push({ name, srgb, width: size, height: size, channels: 4, sampler, levels: mipmapped ? fullChain(size, size) : 1, opaque, pixels });
  }
  const baked = bake
    ? await bake({
        batches: built,
        coverage: built.map((batch) => coverageOf(batch, table.materials, images)),
        albedo: albedoOf(table.materials, images),
        lights,
      })
    : null;
  return {
    materials: table.materials,
    batches: baked?.batches ?? built,
    baked: baked && stored(baked.baked, images),
    probes: probes.boxes.length ? { ...probes, faces: null } : null,
    images,
  };
}

/**
 * What was baked as merged data keeps it: light as half floats, as dim light needs, and AO as a grey table texture
 * of its square root added to `images`, which compresses to a byte or half a byte a texel.
 */
function stored({ light, ao, map }: BakedMap, images: TextureImage[]): Baked {
  const channels = channelsOf({ light, ao });
  const texels = (k: number) => map && Float32Array.from({ length: map.width * map.height }, (_, i) => map.texels[channels * i + k]);
  let lightMap: LightMap | null = null;
  if (light && map) {
    const half = new Uint16Array(map.width * map.height * 4).fill(DataUtils.toHalfFloat(1));
    for (let i = 0; i < map.width * map.height; i++)
      for (let k = 0; k < 3; k++) half[4 * i + k] = DataUtils.toHalfFloat(Math.min(65504, map.texels[channels * i + k]));
    lightMap = { width: map.width, height: map.height, texels: half };
  }
  const occlusion = ao ? texels(channels - 1) : null;
  if (!map || !occlusion) return { light: light ? { map: lightMap } : null, ao: ao ? { map: null } : null };
  const sampler = { wrapS: ClampToEdgeWrapping, wrapT: ClampToEdgeWrapping, magFilter: LinearFilter, minFilter: LinearMipmapLinearFilter, anisotropy: 1 };
  // RGBA, as the encoders take it, grey; they average its mip levels.
  const pixels = new Uint8Array(occlusion.length * 4).fill(255);
  for (let i = 0; i < occlusion.length; i++)
    pixels[4 * i] = pixels[4 * i + 1] = pixels[4 * i + 2] = Math.round(Math.sqrt(Math.min(1, Math.max(0, occlusion[i]))) * 255);
  images.push({
    name: "baked",
    srgb: false,
    width: map.width,
    height: map.height,
    channels: 1,
    sampler,
    levels: fullChain(map.width, map.height),
    opaque: true,
    pixels,
  });
  return { light: light ? { map: lightMap } : null, ao: { map: images.length - 1 } };
}

/** How many mip levels halving `width`×`height` down to 1×1 gives. */
const fullChain = (width: number, height: number) => Math.floor(Math.log2(Math.max(width, height))) + 1;

/** A material the table cannot hold, kept as its JSON: one without textures or nodes, which JSON holds whole. */
function keptJSON(material: Material, mesh: string, batch: number): MaterialJSON {
  const name = material.name || material.type;
  if ("isNodeMaterial" in material || "isShaderMaterial" in material)
    throw new Error(`@drawcall/mesh: "${mesh}" draws with "${name}", a node or shader material that is not standard, which a merged mesh cannot keep`);
  const textures = Object.entries(material).flatMap(([key, value]) => (value instanceof Texture ? [key] : []));
  if (textures.length)
    throw new Error(
      `@drawcall/mesh: material "${name}" of "${mesh}" is not one the table holds, such as a physical material with a clear coat, but has ${textures.join(", ")}; only table materials keep textures`,
    );
  // The table's rule for userData, so that a stored mesh reads it back as built.
  json(material.userData, (reason) => new Error(`@drawcall/mesh: material "${name}" ${reason}`));
  // A uuid of the batch rather than the material's, which is random, so that the same source stores the same bytes.
  return { ...material.toJSON(), uuid: `@drawcall/mesh kept ${batch}` };
}
