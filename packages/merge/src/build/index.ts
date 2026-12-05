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
import { channelsOf, UNBAKED, type BakeInput, type BakedMaps, type BakeOutput, type BuiltData, type BatchData, type TextureImage } from "../data.ts";
import { draw } from "./draw.ts";
import { albedoOf, coverageOf, emissionOf } from "./coverage.ts";
import { BatchBuilder } from "./batch.ts";
import { TableBuilder, stateOf } from "./table.ts";
import { inTable, plainJSON, unstorable } from "../unstorable.ts";
import { sourceOf, trianglesOf } from "./source.ts";
import { trianglesByProbe } from "./probes.ts";

export { capture } from "./capture.ts";

/**
 * Bakes over the merged batches of every part at once, returning per part its batches, unwrapped into a map
 * or with their values, and the maps, or null where nothing is baked.
 */
export type Bake = (input: BakeInput) => Promise<BakeOutput | null>;

/**
 * Merge the meshes of `source`, an object or a list of parts, in world space into batches: per part, one batch per
 * pipeline state of the table's materials, which hold their factors and textures in the table, and one per material
 * kept as it is. With `bake`, also baked maps of its lights and AO, baked over every part at once, wherever in the
 * source its lights stand. Its reflection probes are placed, for `capture` to capture. `renderer` bakes the table's
 * textures, which a `BlockEncoder` then compresses for the GPU that draws them.
 */
export async function build(source: Object3D | Object3D[], renderer: WebGPURenderer, bake?: Bake): Promise<BuiltData> {
  const { pieces, parts, lights, probes } = sourceOf(source);
  if (!parts.length) throw new Error("@drawcall/mesh: the source gives no parts");
  // A part that draws nothing is a mistake, such as an object left empty: lamps and probes need no part of their own.
  parts.forEach(({ name }, part) => {
    if (!pieces.some((piece) => piece.part === part)) throw new Error(`@drawcall/mesh: ${name} has no visible meshes`);
  });
  if (lights.length && !bake) throw new Error("@drawcall/mesh: the source has lights, which only a bake takes");
  const table = new TableBuilder();
  const batches = new Map<string, BatchBuilder>();
  const batch = (key: string, make: () => BatchBuilder) => {
    let found = batches.get(key);
    if (!found) batches.set(key, (found = make()));
    return found;
  };
  for (const piece of pieces) {
    const { part, material, castShadow, receiveShadow } = piece;
    const triangles = trianglesOf(piece);
    if (inTable(material)) {
      const state = stateOf(material);
      // three lights a normal map by a geometry's tangents where it has them: such pieces draw in a batch that keeps
      // them.
      const tangents = material.normalMap !== null && piece.geometry.getAttribute("tangent") !== undefined;
      const builder = batch(`${part} table ${JSON.stringify(state)} ${tangents}`, () => new BatchBuilder(part, { state }, tangents));
      const id = table.idOf(material, castShadow, receiveShadow);
      for (const [probe, taken] of trianglesByProbe(piece, triangles, probes)) builder.add(piece, id, taken, probe);
    } else {
      const kept = () => ({ kept: keptJSON(material, piece.name, batches.size), castShadow, receiveShadow });
      batch(`${part} kept ${material.uuid} ${castShadow} ${receiveShadow}`, () => new BatchBuilder(part, kept(), false)).add(piece, 0, triangles);
    }
  }
  const built = parts.map((): BatchData[] => []);
  for (const builder of batches.values()) {
    const data = builder.build();
    built[data.part].push(data);
  }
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
    images.push({ name, srgb, width: size, height: size, sampler, levels: mipmapped ? fullChain(size, size) : 1, opaque, pixels });
  }
  const baked = bake
    ? await bake({
        parts: built.map((batches, part) => ({ ...parts[part], batches, coverage: batches.map((batch) => coverageOf(batch, table.materials, images)) })),
        albedo: albedoOf(table.materials, images),
        emission: emissionOf(table.materials, images),
        lights,
      })
    : null;
  return {
    listed: Array.isArray(source),
    materials: table.materials,
    batches: (baked?.parts.map(({ batches }) => batches) ?? built).flat(),
    baked: baked?.parts.map(({ baked }) => baked) ?? built.map(() => UNBAKED),
    maps: baked?.maps.map((map) => stored(map, images)) ?? [],
    probes: probes.boxes.length ? { ...probes, faces: null } : null,
    images,
  };
}

/**
 * A map of what was baked as merged data keeps it: light as RGB9E5 and occlusion as half floats, as dim light and AO
 * need, and the bent direction as a table texture added to `images`, which compresses to a byte a texel.
 */
function stored({ light, ao, width, height, texels }: BakeOutput["maps"][number], images: TextureImage[]): BakedMaps {
  const channels = channelsOf({ light, ao });
  const count = width * height;
  const sky = channels - 4;
  let bent: number | null = null;
  if (ao) {
    const pixels = new Uint8Array(count * 4).fill(255);
    for (let i = 0; i < count; i++)
      for (let k = 0; k < 3; k++) pixels[4 * i + k] = Math.round(Math.min(1, Math.max(0, texels[channels * i + sky + 1 + k] * 0.5 + 0.5)) * 255);
    const sampler = { wrapS: ClampToEdgeWrapping, wrapT: ClampToEdgeWrapping, magFilter: LinearFilter, minFilter: LinearMipmapLinearFilter, anisotropy: 1 };
    bent = images.push({ name: "baked bent directions", srgb: false, width, height, sampler, levels: fullChain(width, height), opaque: true, pixels }) - 1;
  }
  return {
    width,
    height,
    light: light
      ? Uint32Array.from({ length: count }, (_, i) => sharedExponent(texels[channels * i], texels[channels * i + 1], texels[channels * i + 2]))
      : null,
    occlusion: ao ? Uint16Array.from({ length: count }, (_, i) => DataUtils.toHalfFloat(Math.min(1, Math.max(0, texels[channels * i + sky])))) : null,
    bent,
  };
}

/** Red, green and blue as RGB9E5, rounded: nine bits of mantissa each, by one exponent, as WebGPU's rgb9e5ufloat reads them. */
function sharedExponent(r: number, g: number, b: number): number {
  const [BIAS, BITS] = [15, 9];
  const rgb = [r, g, b].map((v) => Math.min(65408, Math.max(0, v)));
  let exponent = Math.max(-BIAS - 1, Math.floor(Math.log2(Math.max(...rgb, 2 ** -24)))) + 1 + BIAS;
  if (Math.round(Math.max(...rgb) / 2 ** (exponent - BIAS - BITS)) === 1 << BITS) exponent++;
  const [mr, mg, mb] = rgb.map((v) => Math.round(v / 2 ** (exponent - BIAS - BITS)));
  return (mr | (mg << 9) | (mb << 18) | (exponent << 27)) >>> 0;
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
    throw new Error(`@drawcall/mesh: in "${mesh}", ${unstorable(material)}, and has ${textures.join(", ")}; only table materials keep textures`);
  // The table's rule for userData, so that a stored mesh reads it back as built.
  if (!plainJSON(material.userData))
    throw new Error(`@drawcall/mesh: in "${mesh}", material "${name}" has userData that is not plain JSON, which its stored JSON keeps`);
  // A uuid of the batch rather than the material's, which is random, so that the same source stores the same bytes.
  return { ...material.toJSON(), uuid: `@drawcall/mesh kept ${batch}` };
}
