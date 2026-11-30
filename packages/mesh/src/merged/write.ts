import { rebatch, type BatchData, type BuiltData } from "@drawcall/merge";
import { MeshoptDecoder } from "meshoptimizer/decoder";
import { MeshoptEncoder } from "meshoptimizer/encoder";
import { gzipSync } from "node:zlib";
import { DoubleSide } from "three/webgpu";
import { GltfWriter } from "./gltf.ts";
import { encodeHalves, encodeMaps } from "./pixels.ts";
import { ATTRIBUTES, BAKED, BAKED_BITS, BIN, COMPONENT, EXTENSION, type EncodeFile, type GltfMaterial, type RootExtension } from "./schema.ts";

/** A merged mesh as written: its glTF's JSON and the files it names by URI, stored beside it. */
export interface WrittenMerged {
  json: Uint8Array;
  files: { uri: string; file: Uint8Array }[];
}

/**
 * `merged` as a glTF's JSON and the files it names: its binary file and its textures' image files, each of which a
 * page compresses as it arrives. Textures of a single colour, whose files are a few bytes, are in the binary file.
 */
export async function writeMerged(merged: BuiltData, encodeFile: EncodeFile): Promise<WrittenMerged> {
  const { materials, batches, baked, probes, images } = merged;
  await Promise.all([MeshoptEncoder.ready, MeshoptDecoder.ready]);
  const writer = new GltfWriter();
  const faces = probes?.faces;
  if (probes && !faces) throw new Error("@drawcall/mesh: a merged mesh's reflection probes were not captured");
  // Every file encoded at once, then added in order, so that the same mesh stores the same bytes.
  const [textureFiles, mapsFile, levelFiles] = await Promise.all([
    Promise.all(
      images.map(async ({ pixels, width, height, srgb }) => {
        const single = uniform(pixels);
        return { single, file: await encodeFile(pixels, width, height, single ? "exact" : srgb ? "colour" : "data") };
      }),
    ),
    baked?.maps ? encodeMaps(baked.maps, encodeFile) : null,
    faces &&
      Promise.all(
        faces.levels.map((chain) =>
          Promise.all(
            chain.map((texels, level) => {
              const side = Math.max(1, faces.size >> level);
              return encodeHalves(texels, side, side * 12, encodeFile);
            }),
          ),
        ),
      ),
  ]);
  const files: WrittenMerged["files"] = [];
  images.forEach((image, index) => {
    const { single, file } = textureFiles[index];
    const uri = `${index}.webp`;
    if (!single) files.push({ uri, file });
    const texture = { width: image.width, height: image.height, levels: image.levels, opaque: image.opaque };
    writer.texture(writer.image(single ? file : uri), image.sampler, image.name, texture);
  });
  const looks = looksOf(batches);
  // A row's glTF material index is its material ID.
  materials.forEach((row, id) => writer.material(row, looks.get(id) ?? {}));
  for (const batch of batches) writeBatch(writer, batch);
  const root: RootExtension = {
    baked: baked && {
      light: baked.light,
      ao: baked.ao,
      maps: baked.maps && mapsFile && { width: baked.maps.width, height: baked.maps.height, view: writer.embed(mapsFile), bent: baked.maps.bent },
    },
    probes:
      probes && faces && levelFiles
        ? {
            boxes: probes.boxes,
            positions: probes.positions,
            size: faces.size,
            skip: faces.skip,
            lods: faces.lods,
            views: levelFiles.map((chain) => chain.map((file) => writer.embed(file))),
          }
        : null,
  };
  const { json, bin } = writer.gltf(root);
  // gzip-compressed, as meshoptimizer's codecs expect their output to be, whose trailer browsers check as they inflate.
  return { json, files: [{ uri: BIN, file: gzipSync(bin) }, ...files] };
}

/** `batch` as a node and mesh: a primitive per material of its table, or one of no glTF material for a kept one. */
function writeBatch(writer: GltfWriter, unordered: BatchData): void {
  const { batch, ranges } = grouped(unordered);
  const vertices = batch.position.length / 3;
  const centre = [0, 1, 2].map((k) => {
    let [low, high] = [Infinity, -Infinity];
    for (let v = 0; v < vertices; v++) [low, high] = [Math.min(low, batch.position[3 * v + k]), Math.max(high, batch.position[3 * v + k])];
    return (low + high) / 2;
  });
  const arrays = { ...batch, position: batch.position.map((x, i) => x - centre[i % 3]) };
  const attributes: Record<string, number> = {};
  for (const key of ["position", "normal", "tangent", "uv", "color"] as const) {
    const array = arrays[key];
    if (array) attributes[ATTRIBUTES[key].name] = writer.attribute(array, ATTRIBUTES[key]);
  }
  const places = { type: "VEC2", componentType: COMPONENT.UNSIGNED_SHORT, normalized: true } as const;
  if (batch.bakedUv) attributes[BAKED.bakedUv] = writer.attribute(batch.bakedUv, places);
  if (batch.bakedBackUv) attributes[BAKED.bakedBackUv] = writer.attribute(batch.bakedBackUv, places);
  for (const side of ["baked", "bakedBack"] as const) Object.assign(attributes, bakedAttributes(writer, batch[side], vertices, BAKED[side]));
  const material = batch.material;
  const indices = writer.indices(batch.index, ranges);
  const primitives = ranges.map(({ material: row }, i) => ({ attributes, indices: indices[i], ...("state" in material && { material: row }) }));
  writer.node({ primitives, extensions: { [EXTENSION]: material } }, centre);
}

/**
 * The accessors of what was baked at each vertex, `values` interleaved per vertex as light's three then AO's four, of
 * those baked: one view, stored as 16-bit mantissas, of an accessor per kind, which glTF's types of at most four
 * components need.
 */
function bakedAttributes(writer: GltfWriter, values: Float32Array | null, vertices: number, names: { light: string; ao: string }): Record<string, number> {
  if (!values) return {};
  const channels = values.length / vertices;
  const stride = channels * 4;
  const view = writer.vertices(values, vertices, stride, BAKED_BITS);
  const accessor = (byteOffset: number, type: "VEC3" | "VEC4") =>
    writer.accessor({ bufferView: view, byteOffset, componentType: COMPONENT.FLOAT, count: vertices, type });
  // Light's three come first where it was baked, as `channelsOf` orders them.
  if (channels === 7) return { [names.light]: accessor(0, "VEC3"), [names.ao]: accessor(12, "VEC4") };
  return channels === 3 ? { [names.light]: accessor(0, "VEC3") } : { [names.ao]: accessor(0, "VEC4") };
}

/**
 * `batch` with its triangles grouped by material, in the order of their IDs, and each group's in the order a GPU's
 * vertex cache reuses most, its vertices in the order they are first drawn, those it draws only: meshoptimizer's codecs
 * store such a batch in fewer bytes. A material's vertices are its own, so each group is reordered alone.
 */
function grouped(batch: BatchData): { batch: BatchData; ranges: { material: number; start: number; count: number }[] } {
  const ids = batch.materialId;
  const triangles = batch.index.length / 3;
  const groups = new Map<number, number[]>();
  for (let t = 0; t < triangles; t++) {
    const id = ids ? ids[batch.index[3 * t]] : 0;
    let group = groups.get(id);
    if (!group) groups.set(id, (group = []));
    group.push(t);
  }
  const index = new Uint32Array(batch.index.length);
  const from: number[] = [];
  const ranges: { material: number; start: number; count: number }[] = [];
  let start = 0;
  for (const [material, group] of [...groups].sort(([a], [b]) => a - b)) {
    const source = new Uint32Array(group.length * 3);
    group.forEach((t, i) => source.set(batch.index.subarray(3 * t, 3 * t + 3), 3 * i));
    const local = source.slice();
    const [remap, count] = MeshoptEncoder.reorderMesh(local, true, true);
    const offset = from.length;
    for (const vertex of source) from[offset + remap[vertex]] = vertex;
    from.length = offset + count;
    index.set(
      local.map((v) => v + offset),
      start,
    );
    ranges.push({ material, start, count: local.length });
    start += local.length;
  }
  return { batch: rebatch(batch, index, from), ranges };
}

/** Per material ID, how a viewer draws it: the sides and blending of the draw it is in, which the table keeps per draw. */
function looksOf(batches: BatchData[]): Map<number, Pick<GltfMaterial, "doubleSided" | "alphaMode">> {
  const looks = new Map<number, Pick<GltfMaterial, "doubleSided" | "alphaMode">>();
  for (const { material, materialId } of batches) {
    if (!("state" in material) || !materialId) continue;
    const { side, transparent } = material.state;
    const look = { ...(side === DoubleSide && { doubleSided: true as const }), ...(transparent === true && { alphaMode: "BLEND" as const }) };
    for (const id of new Set(materialId)) looks.set(id, look);
  }
  return looks;
}

/** Whether every texel of `pixels` has one colour. */
function uniform(pixels: Uint8Array): boolean {
  for (let i = 4; i < pixels.length; i++) if (pixels[i] !== pixels[i % 4]) return false;
  return true;
}
