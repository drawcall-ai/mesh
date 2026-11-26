import { Texture, type Material, type MaterialJSON, type Object3D, type WebGPURenderer } from "three/webgpu";
import { deviceOf } from "@drawcall/bindless";
import type { BlockFormat, MergedData, TextureData } from "../data.js";
import { bake } from "./bake.js";
import { BlockEncoder, mipChain } from "./blocks.js";
import { BatchBuilder } from "./batch.js";
import { TableBuilder, inTable, json, stateOf } from "./table.js";
import { partsOf } from "./parts.js";

/**
 * Merge `object`'s meshes into batches in world space: one per pipeline state of the table's materials, which hold
 * their factors and textures in the table, and one per material kept as it is. `renderer` bakes the table's textures
 * and encodes them, once per format of `formats`, whose merged meshes it returns in that order.
 */
export async function build(object: Object3D, renderer: WebGPURenderer, formats: readonly BlockFormat[]): Promise<MergedData[]> {
  // A GPU error is only logged otherwise, and the merge stored with what it broke.
  const device = deviceOf(renderer);
  device.pushErrorScope("out-of-memory");
  device.pushErrorScope("validation");
  const merged = merge(object, renderer, formats);
  // The scopes close whether or not the merge failed; a failed merge reports its own error.
  await merged.catch(() => {});
  await device.queue.onSubmittedWorkDone();
  const invalid = await device.popErrorScope();
  const outOfMemory = await device.popErrorScope();
  const failure = invalid ?? outOfMemory;
  if (failure) throw new Error(`@drawcall/mesh: the GPU failed while merging: ${failure.message}`);
  return merged;
}

async function merge(object: Object3D, renderer: WebGPURenderer, formats: readonly BlockFormat[]): Promise<MergedData[]> {
  const parts = partsOf(object);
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
    const options = { side: material.side, colors: material.vertexColors };
    if (inTable(material)) {
      const state = stateOf(material);
      // three lights a normal map by a geometry's tangents where it has them: such parts draw in a batch that keeps
      // them.
      const tangents = material.normalMap !== null && part.geometry.getAttribute("tangent") !== undefined;
      const id = (facing: 1 | -1) => table.idOf(material, castShadow, receiveShadow, facing, tangents);
      batch(`table ${JSON.stringify(state)} ${tangents}`, () => new BatchBuilder({ state }, tangents)).add(part, { ...options, id });
    } else {
      const kept = () => ({ kept: keptJSON(material, part.name), castShadow, receiveShadow });
      batch(`kept ${material.uuid} ${castShadow} ${receiveShadow}`, () => new BatchBuilder(kept(), false)).add(part, { ...options, id: () => 0 });
    }
  }
  table.fillDefaults();
  const textures = formats.map((): TextureData[] => []);
  const encoder = new BlockEncoder(renderer);
  try {
    // One texture's texels at a time: a 4K one takes 64 MB.
    for (const recipe of table.recipes) {
      const { srgb, size, mipmapped, sampler } = recipe;
      const chain = mipChain(await bake(renderer, recipe), size, srgb, mipmapped);
      const name = recipe.channels.flatMap((channel) => (typeof channel === "number" ? [] : [channel.texture.name])).join(", ") || "a default";
      for (const [i, format] of formats.entries()) textures[i].push({ name, srgb, size, sampler, levels: await encoder.encode(format, chain) });
    }
  } finally {
    encoder.destroy();
  }
  const merged = [...batches.values()].map((builder) => builder.build(table.recipes.length > 0));
  return formats.map((format, i) => ({ format, materials: table.materials, textures: textures[i], batches: merged }));
}

/** A material the table cannot hold, kept as its JSON: one without textures or nodes, which JSON holds whole. */
function keptJSON(material: Material, mesh: string): MaterialJSON {
  const name = material.name || material.type;
  if ("isNodeMaterial" in material || "isShaderMaterial" in material)
    throw new Error(`@drawcall/mesh: "${mesh}" draws with "${name}", a node or shader material that is not standard, which a merged mesh cannot keep`);
  const textures = Object.entries(material).flatMap(([key, value]) => (value instanceof Texture ? [key] : []));
  if (textures.length)
    throw new Error(
      `@drawcall/mesh: material "${name}" of "${mesh}" is not a plain standard material, which the table holds, but has ${textures.join(", ")}; only table materials keep textures`,
    );
  // The table's rule for userData, so that a stored mesh reads it back as built.
  json(material.userData, (reason) => new Error(`@drawcall/mesh: material "${name}" ${reason}`));
  return material.toJSON();
}
