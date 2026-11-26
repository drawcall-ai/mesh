import { Texture, type Material, type MaterialJSON, type Object3D, type WebGPURenderer } from "three/webgpu";
import type { BlockFormat, Merged, TextureData } from "../merged.js";
import { bake } from "./bake.js";
import { BlockEncoder } from "./blocks.js";
import { BatchBuilder } from "./geometry.js";
import { Table, isTable, stateOf } from "./materials.js";
import { partsOf } from "./parts.js";

/**
 * Merge `object`'s meshes into batches in world space: one per pipeline state of the table's materials, which hold
 * their factors and textures in the table, and one per material kept as it is. `renderer` bakes the table's textures
 * and encodes them, once per format of `formats`, whose merged scenes it returns in that order.
 */
export async function build(object: Object3D, renderer: WebGPURenderer, formats: readonly BlockFormat[]): Promise<Merged[]> {
  const parts = partsOf(object);
  if (!parts.length) throw new Error("CachedMergedMeshLoader: the source has no visible meshes");
  const table = new Table();
  const batches = new Map<string, BatchBuilder>();
  const batch = (key: string, make: () => BatchBuilder) => {
    let found = batches.get(key);
    if (!found) batches.set(key, (found = make()));
    return found;
  };
  for (const part of parts) {
    const { material, castShadow, receiveShadow } = part;
    const options = { side: material.side, colors: material.vertexColors };
    if (isTable(material)) {
      const state = stateOf(material);
      const id = table.idOf(material, castShadow, receiveShadow);
      batch(`table ${JSON.stringify(state)}`, () => new BatchBuilder({ state }, false, false, true)).add(part, { ...options, id });
    } else {
      const json = () => keptJSON(material, part.name);
      batch(`kept ${material.uuid} ${castShadow} ${receiveShadow}`, () => new BatchBuilder({ json: json() }, castShadow, receiveShadow, false)).add(part, {
        ...options,
        id: 0,
      });
    }
  }
  table.fillDefaults();
  const textures = formats.map((): TextureData[] => []);
  const encoder = new BlockEncoder(renderer);
  try {
    // One texture's texels at a time: a 4K one takes 64 MB.
    for (const recipe of table.recipes) {
      const pixels = await bake(renderer, recipe);
      const { srgb, size, sampler } = recipe;
      for (const [i, format] of formats.entries()) textures[i].push({ srgb, size, sampler, levels: await encoder.encode(format, pixels, size, srgb) });
    }
  } finally {
    encoder.destroy();
  }
  const merged = [...batches.values()].map((builder) => builder.build());
  return formats.map((format, i) => ({ format, materials: table.materials, textures: textures[i], batches: merged }));
}

/** A material the table cannot hold, kept as its JSON: one without textures or nodes, which JSON holds whole. */
function keptJSON(material: Material, mesh: string): MaterialJSON {
  const name = material.name || material.type;
  if ("isNodeMaterial" in material) throw new Error(`CachedMergedMeshLoader: "${mesh}" draws with node material "${name}", which is neither standard nor JSON`);
  const textures = Object.entries(material).flatMap(([key, value]) => (value instanceof Texture ? [key] : []));
  if (textures.length)
    throw new Error(
      `CachedMergedMeshLoader: material "${name}" of "${mesh}" is not a standard material but has ${textures.join(", ")}; only standard materials keep textures`,
    );
  return material.toJSON();
}
