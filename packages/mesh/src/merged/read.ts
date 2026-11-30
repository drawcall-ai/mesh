import { SRGB, SLOTS, type DrawnBatch, type MaterialData, type MergedData, type TextureImage } from "@drawcall/merge";
import { MeshoptDecoder } from "meshoptimizer/decoder";
import { samplerOfGltf, standardOfGltf } from "./material.ts";
import { decodeHalves, decodeMaps } from "./pixels.ts";
import { ATTRIBUTES, BAKED, EXTENSION, MESHOPT, type DecodeFile, type MergedGltf } from "./schema.ts";

/** Loads the file a glTF names at `uri`, relative to it, or undefined where there is none. */
type LoadUri = (uri: string) => Promise<Uint8Array | undefined>;

/**
 * The merged mesh of the glTF JSON `writeMerged` wrote, whose binary file, gzip-compressed, `gzipped` gives and whose
 * other files `load` loads, every one at once: all but its textures, decoded as `merged` resolves, and each texture as
 * its image file arrives and decodes; each undefined where its file is missing, the binary file included.
 */
export function readMerged(
  file: Uint8Array,
  decodeFile: DecodeFile,
  gzipped: Promise<Uint8Array | undefined>,
  load: LoadUri,
): { merged: Promise<Omit<MergedData, "format" | "textures"> | undefined>; images: Promise<TextureImage | undefined>[] } {
  // The entry's version names the layout `writeMerged` writes.
  const json: MergedGltf = JSON.parse(new TextDecoder().decode(file));
  const bin = gzipped.then((file) => file && gunzip(file));
  /** Image `index`'s file, at its URI or in the binary file, undefined where it is missing. */
  const imageOf = async (index: number) => {
    const image = (json.images ?? [])[index];
    if (image.uri !== undefined) return load(image.uri);
    const bytes = await bin;
    return bytes && viewOf(json, bytes, image.bufferView);
  };
  const materials = (json.materials ?? []).map((material): MaterialData => {
    const { castShadow, receiveShadow, values } = material.extensions[EXTENSION];
    return { ...standardOfGltf(material), ...values, castShadow, receiveShadow };
  });
  // glTF tells colour from data by the slot a texture is read in.
  const srgb = new Set(materials.flatMap(({ maps }) => SLOTS.flatMap((slot) => (SRGB[slot] && maps[slot] ? [maps[slot].texture] : []))));
  const images = (json.textures ?? []).map(async (texture, index): Promise<TextureImage | undefined> => {
    const { width, height, levels, opaque } = texture.extensions[EXTENSION];
    const sampler = samplerOfGltf((json.samplers ?? [])[texture.sampler]);
    const bytes = await imageOf(texture.extensions.EXT_texture_webp.source);
    return bytes && { name: texture.name, srgb: srgb.has(index), width, height, sampler, levels, opaque, pixels: await decodeFile(bytes) };
  });
  const merged = (async () => {
    const bytes = await bin;
    if (!bytes) return undefined;
    await MeshoptDecoder.ready;
    const view = (index: number) => viewOf(json, bytes, index);
    const batches = json.meshes.map((mesh, index) => readBatch(json, view, mesh, json.nodes[index].translation));
    const { baked, probes } = json.extensions[EXTENSION];
    return {
      materials,
      batches,
      baked: baked && {
        light: baked.light,
        ao: baked.ao,
        maps: baked.maps && {
          width: baked.maps.width,
          height: baked.maps.height,
          bent: baked.maps.bent,
          ...(await decodeMaps(view(baked.maps.view), baked, decodeFile)),
        },
      },
      probes: probes && {
        boxes: probes.boxes,
        positions: probes.positions,
        faces: {
          size: probes.size,
          skip: probes.skip,
          lods: probes.lods,
          levels: await Promise.all(probes.views.map((chain) => Promise.all(chain.map((index) => decodeHalves(view(index), decodeFile))))),
        },
      },
    };
  })();
  return { merged, images };
}

/** Buffer view `index` of `json`, in binary file `bin`, decoded where meshoptimizer compressed it. */
function viewOf(json: MergedGltf, bin: Uint8Array, index: number): Uint8Array {
  const { byteOffset, byteLength, extensions } = json.bufferViews[index];
  const meshopt = extensions?.[MESHOPT];
  if (!meshopt) return bin.subarray(byteOffset, byteOffset + byteLength);
  const decoded = new Uint8Array(meshopt.count * meshopt.byteStride);
  const source = bin.subarray(meshopt.byteOffset, meshopt.byteOffset + meshopt.byteLength);
  MeshoptDecoder.decodeGltfBuffer(decoded, meshopt.count, meshopt.byteStride, source, meshopt.mode, meshopt.filter);
  return decoded;
}

/**
 * The batch of glTF mesh `mesh`, at `origin`: its primitives' attributes, which they share, and triangles, ranges of
 * one view in order.
 */
function readBatch(json: MergedGltf, view: (index: number) => Uint8Array, mesh: MergedGltf["meshes"][number], origin: number[]): DrawnBatch {
  const material = mesh.extensions[EXTENSION];
  const { attributes } = mesh.primitives[0];
  const { accessors } = json;
  /** The decoded view of attribute `name`'s accessor, which holds the whole of it, or null for one the batch lacks. */
  const values = (name: string) => {
    const index = attributes[name];
    return index === undefined ? null : view(accessors[index].bufferView);
  };
  const floats = (bytes: Uint8Array | null) => bytes && new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  // Octahedral normals and tangents decode to a signed byte per component, four per vertex.
  const units = (bytes: Uint8Array | null) => bytes && new Int8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const shorts = (bytes: Uint8Array | null) => bytes && new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
  const [position, normal] = [floats(values(ATTRIBUTES.position.name)), units(values(ATTRIBUTES.normal.name))];
  const triangles = mesh.primitives.map(({ indices }) => accessors[indices]);
  const indexBytes = view(triangles[0].bufferView);
  if (!position || !normal) throw new Error("@drawcall/mesh: a stored batch has no geometry");
  const index = new Uint32Array(indexBytes.buffer, indexBytes.byteOffset, indexBytes.byteLength / 4);
  const materialId = "state" in material ? new Uint16Array(position.length / 3) : null;
  if (materialId)
    mesh.primitives.forEach((primitive, p) => {
      const start = (triangles[p].byteOffset ?? 0) / 4;
      if (primitive.material === undefined) throw new Error("@drawcall/mesh: a stored table batch draws a primitive of no material");
      for (let i = start; i < start + triangles[p].count; i++) materialId[index[i]] = primitive.material;
    });
  // A side's baked values: the one view of its light and AO accessors.
  const baked = (names: { light: string; ao: string }) => floats(values(names.light) ?? values(names.ao));
  return {
    material,
    position,
    normal,
    tangent: units(values(ATTRIBUTES.tangent.name)),
    uv: floats(values(ATTRIBUTES.uv.name)),
    color: values(ATTRIBUTES.color.name),
    materialId,
    bakedUv: shorts(values(BAKED.bakedUv)),
    bakedBackUv: shorts(values(BAKED.bakedBackUv)),
    baked: baked(BAKED.baked),
    bakedBack: baked(BAKED.bakedBack),
    index,
    origin,
  };
}

async function gunzip(bytes: Uint8Array): Promise<Uint8Array<ArrayBuffer>> {
  // Blob takes views of plain ArrayBuffers only.
  const owned = bytes.buffer instanceof ArrayBuffer ? new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength) : bytes.slice();
  return new Uint8Array(await new Response(new Blob([owned]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
}
