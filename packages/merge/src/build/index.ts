import {
  ClampToEdgeWrapping,
  LinearFilter,
  LinearMipmapLinearFilter,
  Texture,
  type Material,
  type MaterialJSON,
  type Object3D,
  type WebGPURenderer,
} from "three/webgpu";
import type { BakeInput, BakedMap, BakedData, BatchData, TextureImage } from "../data.ts";
import { draw } from "./draw.ts";
import { albedoOf, coverageOf } from "./coverage.ts";
import { BatchBuilder } from "./batch.ts";
import { TableBuilder, inTable, json, stateOf } from "./table.ts";
import { partsOf } from "./parts.ts";

/**
 * Bakes a signal over merged batches into a map and their vertices, returning them unwrapped into the map; `coverage`
 * gives per batch the share of each triangle that alpha testing keeps, or null for a batch of whole triangles.
 */
export type Bake = (input: BakeInput) => Promise<{ batches: BatchData[]; map: BakedMap }>;

/**
 * Merge `object`'s meshes into batches in world space: one per pipeline state of the table's materials, which hold
 * their factors and textures in the table, and one per material kept as it is; with `bake`, also a baked map.
 * `renderer` bakes the table's textures, which a `BlockEncoder` then compresses for the GPU that draws them.
 */
export async function build(object: Object3D, renderer: WebGPURenderer, bake?: Bake, lit = false): Promise<BakedData> {
  const { parts, lights } = partsOf(object, lit);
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
    images.push({ name, srgb, width: size, height: size, channels: 4, sampler, levels: mipmapped ? fullChain(size, size) : 1, opaque, pixels: [pixels] });
  }
  const baked = bake
    ? await bake({
        batches: built,
        coverage: built.map((batch) => coverageOf(batch, table.materials, images)),
        albedo: albedoOf(table.materials, images),
        lights,
      })
    : { batches: built, map: null };
  const { map } = baked;
  if (map) {
    const { width, height, channels, levels } = map;
    const sampler = { wrapS: ClampToEdgeWrapping, wrapT: ClampToEdgeWrapping, magFilter: LinearFilter, minFilter: LinearMipmapLinearFilter, anisotropy: 1 };
    // RGBA, as the encoders take it, one channel as grey.
    const rgba = (texels: Uint8Array<ArrayBuffer>) => {
      if (channels === 4) return texels;
      const out = new Uint8Array(texels.length * 4).fill(255);
      for (let i = 0; i < texels.length; i++) out[4 * i] = out[4 * i + 1] = out[4 * i + 2] = texels[i];
      return out;
    };
    images.push({ name: "baked", srgb: false, width, height, channels, sampler, levels: levels.length, opaque: true, pixels: levels.map(rgba) });
    if (map.lightmap) {
      const lightmap = map.lightmap.levels;
      images.push({ name: "lightmap", srgb: true, width, height, channels: 4, sampler, levels: lightmap.length, opaque: true, pixels: lightmap });
    }
  }
  const lightmap = map?.lightmap ? { texture: table.recipes.length + 1, scale: map.lightmap.scale } : null;
  return { materials: table.materials, batches: baked.batches, bakedMap: map ? table.recipes.length : null, lightmap, images };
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
