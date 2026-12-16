import { NO_PROBE, type Baked, type BakedMaps, type DrawnBatch, type MergedData, type TextureHeader } from "@drawcall/merge";
import { MeshoptDecoder } from "meshoptimizer/decoder";
import { DataUtils } from "three/webgpu";
import { ATTRIBUTES, BAKED, EXTENSION, GLB, MESHOPT, type DecodeFile, type MergedGltf } from "./schema.ts";

/** A stored table texture: its header, and the image file that holds its texels. */
export interface StoredTexture {
  header: TextureHeader;
  file: Uint8Array;
}

/**
 * The merged mesh of the GLB `writeMerged` wrote: its textures' image files at once, left for their encodes to decode,
 * and all else decoded as `merged` resolves.
 */
export function readMerged(file: Uint8Array, decodeFile: DecodeFile): { merged: Promise<Omit<MergedData, "format" | "textures">>; textures: StoredTexture[] } {
  const { json, bin } = chunksOf(file);
  const view = (index: number) => viewOf(json, bin, index);
  const image = (index: number) => {
    const found = json.images?.[index];
    if (!found) throw new Error(`@drawcall/mesh: a stored merged mesh lacks its image ${index}`);
    return view(found.bufferView);
  };
  const materials = (json.materials ?? []).map((material) => material.extensions[EXTENSION]);
  const textures = (json.textures ?? []).map((texture) => ({ header: texture.extensions[EXTENSION], file: image(texture.extensions.EXT_texture_webp.source) }));
  const merged = (async () => {
    await MeshoptDecoder.ready;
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
          ...(await decodeMaps(image(baked.maps.image), baked, decodeFile)),
        },
      },
      probes: probes && {
        boxes: probes.boxes,
        positions: probes.positions,
        faces: {
          size: probes.size,
          skip: probes.skip,
          lods: probes.lods,
          levels: await Promise.all(probes.images.map((chain) => Promise.all(chain.map((index) => decodeHalves(image(index), decodeFile))))),
        },
      },
    };
  })();
  return { merged, textures };
}

/**
 * The JSON and binary chunks of GLB `file`, as `GltfWriter` writes it: the JSON first. A file shorter than its header
 * says, such as one cut off in storage, fails.
 */
function chunksOf(file: Uint8Array): { json: MergedGltf; bin: Uint8Array } {
  const view = new DataView(file.buffer, file.byteOffset, file.byteLength);
  if (file.byteLength < 28 || view.getUint32(0, true) !== GLB.magic || view.getUint32(8, true) !== file.byteLength)
    throw new Error("@drawcall/mesh: a stored merged mesh is not a whole GLB");
  const jsonLength = view.getUint32(12, true);
  // The entry's version names the layout `writeMerged` writes.
  const json: MergedGltf = JSON.parse(new TextDecoder().decode(file.subarray(20, 20 + jsonLength)));
  const binLength = view.getUint32(20 + jsonLength, true);
  return { json, bin: file.subarray(28 + jsonLength, 28 + jsonLength + binLength) };
}

/** Buffer view `index` of `json`, in binary chunk `bin`, decoded where meshoptimizer compressed it. */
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
  // Each vertex's material ID and probe, its primitive's; only table batches have either.
  const probes = mesh.primitives.map((primitive) => primitive.extensions?.[EXTENSION]?.probe ?? NO_PROBE);
  const materialId = "state" in material ? new Uint16Array(position.length / 3) : null;
  const probe = probes.some((value) => value !== NO_PROBE) ? new Uint16Array(position.length / 3) : null;
  if (materialId)
    mesh.primitives.forEach(({ material: id }, p) => {
      if (id === undefined) throw new Error("@drawcall/mesh: a stored table batch draws a primitive of no material");
      const start = (triangles[p].byteOffset ?? 0) / 4;
      for (let i = start; i < start + triangles[p].count; i++) {
        materialId[index[i]] = id;
        if (probe) probe[index[i]] = probes[p];
      }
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
    probe,
    bakedUv: shorts(values(BAKED.bakedUv)),
    bakedBackUv: shorts(values(BAKED.bakedBackUv)),
    baked: baked(BAKED.baked),
    bakedBack: baked(BAKED.bakedBack),
    index,
    origin,
  };
}

// The floats of what a merged mesh baked from the lossless image files `writeMerged` stores them in, as browsers decode
// them exactly.

/** The light and occlusion of an image file `encodeMaps` wrote, those `baked`. */
async function decodeMaps(file: Uint8Array, baked: Omit<Baked, "maps">, decodeFile: DecodeFile): Promise<Pick<BakedMaps, "light" | "occlusion">> {
  const image = pixelsOf(await decodeFile(file));
  const count = image.length / 8;
  const light = baked.light ? new Uint32Array(count) : null;
  const occlusion = baked.ao ? new Uint16Array(count) : null;
  for (let t = 0; t < count; t++) {
    const [a, b] = [4 * t, 4 * (count + t)];
    if (light) light[t] = (image[a] | (image[a + 1] << 8) | (image[a + 2] << 16) | (image[b] << 24)) >>> 0;
    if (occlusion) occlusion[t] = image[b + 1] | (image[b + 2] << 8);
  }
  return { light, occlusion };
}

/** The half float of each exponent and mantissa `encodeHalves` writes, by exponent << 8 | mantissa, built when first read. */
let halves: Uint16Array | undefined;

/** The RGBA half floats of an image file `encodeHalves` wrote, alpha 1. */
async function decodeHalves(file: Uint8Array, decodeFile: DecodeFile): Promise<Uint16Array<ArrayBuffer>> {
  const image = pixelsOf(await decodeFile(file));
  const count = image.length / 8;
  const one = DataUtils.toHalfFloat(1);
  halves ??= Uint16Array.from({ length: 1 << 16 }, (_, i) => DataUtils.toHalfFloat(Math.min(65504, ((i & 255) / 255) * 2 ** ((i >> 8) - 128))));
  const texels = new Uint16Array(count * 4);
  for (let t = 0; t < count; t++) {
    const exponent = image[4 * (count + t)] << 8;
    for (let k = 0; k < 3; k++) texels[4 * t + k] = halves[exponent | image[4 * t + k]];
    texels[4 * t + 3] = one;
  }
  return texels;
}

/** The RGBA8 texels of a decoded image file, read from a bitmap through a canvas, exact for an opaque one, closing the bitmap. */
function pixelsOf(image: Uint8Array | ImageBitmap): Uint8Array {
  if (image instanceof Uint8Array) return image;
  const { width, height } = image;
  try {
    const context = new OffscreenCanvas(width, height).getContext("2d");
    if (!context) throw new Error("@drawcall/mesh: this browser cannot read an image's texels");
    context.drawImage(image, 0, 0);
    return new Uint8Array(context.getImageData(0, 0, width, height).data.buffer);
  } finally {
    image.close();
  }
}
