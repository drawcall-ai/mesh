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
import { channelsOf, NO_PROBE, type BakeInput, type Baked, type BakeOutput, type BuiltData, type TextureImage } from "../data.ts";
import { draw } from "./draw.ts";
import { albedoOf, coverageOf, emissionOf } from "./coverage.ts";
import { BatchBuilder } from "./batch.ts";
import { TableBuilder, stateOf } from "./table.ts";
import { inTable, plainJSON, unstorable } from "../unstorable.ts";
import { sourceOf, trianglesOf } from "./source.ts";
import { trianglesByProbe } from "./probes.ts";

export { capture } from "./capture.ts";

/**
 * Bakes over merged batches into a map and their vertices, returning them unwrapped into the map or with their values,
 * or null where there is nothing to bake.
 */
export type Bake = (input: BakeInput) => Promise<BakeOutput | null>;

/**
 * Merge `object`'s meshes into batches in world space: one per pipeline state of the table's materials, which hold
 * their factors and textures in the table, and one per material kept as it is; with `bake`, also baked maps of its
 * lights and AO. Its reflection probes are placed, for `capture` to capture. `renderer` bakes the table's textures,
 * which a `BlockEncoder` then compresses for the GPU that draws them.
 */
export async function build(object: Object3D, renderer: WebGPURenderer, bake?: Bake): Promise<BuiltData> {
  const { pieces, lights, portals, probes } = sourceOf(object);
  if (lights.length && !bake) throw new Error("@drawcall/mesh: the source has lights, which only a bake takes");
  if (!pieces.length) throw new Error("@drawcall/mesh: the source has no visible meshes");
  const table = new TableBuilder();
  const batches = new Map<string, BatchBuilder>();
  const batch = (key: string, make: () => BatchBuilder) => {
    let found = batches.get(key);
    if (!found) batches.set(key, (found = make()));
    return found;
  };
  for (const piece of pieces) {
    const { material, castShadow, receiveShadow } = piece;
    if (inTable(material)) {
      const state = stateOf(material);
      // three lights a normal map by a geometry's tangents where it has them: such pieces draw in a batch that keeps
      // them.
      const tangents = material.normalMap !== null && piece.geometry.getAttribute("tangent") !== undefined;
      const id = table.idOf(material, castShadow, receiveShadow);
      // Triangles that take no probe draw apart, by shaders that read none.
      for (const [probe, triangles] of trianglesByProbe(piece, probes.boxes)) {
        const key = `table ${JSON.stringify(state)} ${tangents} ${probe === NO_PROBE ? "unprobed" : "probed"}`;
        batch(key, () => new BatchBuilder({ state }, tangents)).add(piece, id, triangles, probe);
      }
    } else {
      const kept = () => ({ kept: keptJSON(material, piece.name, batches.size), castShadow, receiveShadow });
      batch(`kept ${material.uuid} ${castShadow} ${receiveShadow}`, () => new BatchBuilder(kept(), false)).add(piece, 0, trianglesOf(piece));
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
    images.push({ name, srgb, width: size, height: size, sampler, levels: mipmapped ? fullChain(size, size) : 1, opaque, pixels });
  }
  const baked = bake
    ? await bake({
        batches: built,
        coverage: built.map((batch) => coverageOf(batch, table.materials, images)),
        albedo: albedoOf(table.materials, images),
        emission: emissionOf(table.materials, images),
        lights,
        portals,
      })
    : null;
  return {
    materials: table.materials,
    batches: baked?.batches ?? built,
    baked: baked && stored(baked, images),
    probes: probes.boxes.length ? { ...probes, faces: null } : null,
    images,
  };
}

/**
 * What was baked as merged data keeps it: light as RGB9E5 and occlusion as half floats, as dim light and AO need, and
 * the bent direction as a table texture added to `images`, which compresses to a byte a texel.
 */
function stored({ light, ao, map }: BakeOutput, images: TextureImage[]): Baked {
  if (!map) return { light, ao, maps: null };
  const { width, height, texels } = map;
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
  const radiance = light ? new Uint32Array(count) : null;
  const occlusion = ao ? new Uint16Array(count) : null;
  for (let i = 0, at = 0; i < count; i++, at += channels) {
    if (radiance) radiance[i] = sharedExponent(texels[at], texels[at + 1], texels[at + 2]);
    if (occlusion) occlusion[i] = DataUtils.toHalfFloat(Math.min(1, Math.max(0, texels[at + sky])));
  }
  return { light, ao, maps: { width, height, light: radiance, occlusion, bent } };
}

/** Red, green and blue as RGB9E5, rounded: nine bits of mantissa each, by one exponent, as WebGPU's rgb9e5ufloat reads them. */
function sharedExponent(r: number, g: number, b: number): number {
  const [BIAS, BITS] = [15, 9];
  r = Math.min(65408, Math.max(0, r));
  g = Math.min(65408, Math.max(0, g));
  b = Math.min(65408, Math.max(0, b));
  const peak = Math.max(r, g, b);
  let exponent = Math.max(-BIAS - 1, Math.floor(Math.log2(Math.max(peak, 2 ** -24)))) + 1 + BIAS;
  let unit = 2 ** (exponent - BIAS - BITS);
  if (Math.round(peak / unit) === 1 << BITS) {
    exponent++;
    unit *= 2;
  }
  return (Math.round(r / unit) | (Math.round(g / unit) << 9) | (Math.round(b / unit) << 18) | (exponent << 27)) >>> 0;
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
