import { NO_PROBE, rebatch, type BakedMaps, type BatchData, type BuiltData } from "@drawcall/merge";
import { MeshoptDecoder } from "meshoptimizer/decoder";
import { MeshoptEncoder } from "meshoptimizer/encoder";
import { gzipSync } from "node:zlib";
import { DataUtils, DoubleSide } from "three/webgpu";
import { GltfWriter } from "./gltf.ts";
import { ATTRIBUTES, BAKED, BAKED_VALUES, BIN, COMPONENT, EXTENSION, type EncodeFile, type GltfMaterial, type RootExtension } from "./schema.ts";

/**
 * `merged` as a glTF's JSON and the files it names: its binary file and its textures' image files, each of which a
 * page compresses as it arrives.
 */
export async function writeMerged(merged: BuiltData, encodeFile: EncodeFile): Promise<Record<string, Uint8Array>> {
  const { materials, batches, baked, probes, images } = merged;
  await Promise.all([MeshoptEncoder.ready, MeshoptDecoder.ready]);
  const writer = new GltfWriter();
  const bakedMaps = baked?.maps;
  // Every file encoded at once, then added in order, so that the same mesh stores the same bytes.
  const [textureFiles, maps, probeFiles] = await Promise.all([
    Promise.all(images.map(({ pixels, width, height }) => encodeFile(pixels, width, height, fitsPalette(pixels) ? "exact" : "lossy"))),
    bakedMaps && encodeMaps(bakedMaps, encodeFile).then((file) => ({ ...bakedMaps, file })),
    probes && encodeProbes(probes, encodeFile),
  ]);
  const files: Record<string, Uint8Array> = {};
  images.forEach(({ pixels, ...image }, index) => {
    const uri = `${index}.webp`;
    writer.texture(writer.image(uri), image);
    files[uri] = textureFiles[index];
  });
  const looks = looksOf(batches);
  // A row's glTF material index is its material ID.
  materials.forEach((row, id) => writer.material(row, looks.get(id) ?? {}));
  for (const batch of batches) writeBatch(writer, batch);
  const root: RootExtension = {
    baked: baked && {
      light: baked.light,
      ao: baked.ao,
      maps: maps ? { width: maps.width, height: maps.height, view: writer.embed(maps.file), bent: maps.bent } : null,
    },
    probes: probeFiles && { ...probeFiles.probes, views: probeFiles.levels.map((chain) => chain.map((file) => writer.embed(file))) },
  };
  const { json, bin } = writer.gltf(root);
  // gzip-compressed, as meshoptimizer's codecs expect their output to be, whose trailer browsers check as they inflate.
  return { "merged.gltf": json, [BIN]: gzipSync(bin), ...files };
}

/**
 * The reflection probes as their extension lays them out but the views, and each level of their cubemaps as an image
 * file `encodeHalves` wrote.
 */
async function encodeProbes({ boxes, positions, faces }: NonNullable<BuiltData["probes"]>, encodeFile: EncodeFile) {
  if (!faces) throw new Error("@drawcall/mesh: a merged mesh's reflection probes were not captured");
  const levels = await Promise.all(
    faces.levels.map((chain) =>
      Promise.all(
        chain.map((texels, level) => {
          const side = Math.max(1, faces.size >> level);
          return encodeHalves(texels, side, side * 12, encodeFile);
        }),
      ),
    ),
  );
  return { probes: { boxes, positions, size: faces.size, skip: faces.skip, lods: faces.lods }, levels };
}

/**
 * The baked maps' light and occlusion as a lossless image file, a texel's six bytes in two opaque pixels, as browsers
 * decode them exactly: `height` rows of the first three bytes of its RGB9E5 light, then as many of its last and its
 * occlusion's half float, low byte first, each 0 where it was not baked.
 */
async function encodeMaps({ width, height, light, occlusion }: BakedMaps, encodeFile: EncodeFile): Promise<Uint8Array> {
  const count = width * height;
  const image = new Uint8Array(count * 8).fill(255);
  for (let t = 0; t < count; t++) {
    const [word, half] = [light?.[t] ?? 0, occlusion?.[t] ?? 0];
    image.set([word & 255, (word >>> 8) & 255, (word >>> 16) & 255], 4 * t);
    image.set([word >>> 24, half & 255, half >>> 8], 4 * (count + t));
  }
  return encodeFile(image, width, height * 2, "exact");
}

/**
 * RGBA half floats, `width`×`height`, as a lossless image file of shared exponents, as Radiance's RGBE, alpha left
 * out: `height` rows of the red, green and blue mantissas, then as many of their exponent, a byte each, every texel
 * opaque, as browsers decode it exactly. A value is its mantissa / 255 times 2 to its exponent less 128.
 */
async function encodeHalves(texels: Uint16Array, width: number, height: number, encodeFile: EncodeFile): Promise<Uint8Array> {
  const count = width * height;
  const image = new Uint8Array(count * 8).fill(255);
  for (let t = 0; t < count; t++) {
    const rgb = Array.from(texels.subarray(4 * t, 4 * t + 3), DataUtils.fromHalfFloat);
    const max = Math.max(...rgb);
    const exponent = max >= 2 ** -100 ? Math.floor(Math.log2(max)) + 1 : -128;
    image.set(
      rgb.map((value) => Math.min(255, Math.max(0, Math.round((value / 2 ** exponent) * 255)))),
      4 * t,
    );
    image.set([exponent + 128, 0, 0], 4 * (count + t));
  }
  return encodeFile(image, width, height * 2, "exact");
}

/**
 * `batch` as a node and mesh: a primitive per material of its table and reflection probe, or one of no glTF material
 * for a kept one.
 */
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
  const primitives = ranges.map(({ material: row, probe }, i) => ({
    attributes,
    indices: indices[i],
    ...("state" in material && { material: row }),
    ...(probe !== NO_PROBE && { extensions: { [EXTENSION]: { probe } } }),
  }));
  writer.node({ primitives, extensions: { [EXTENSION]: material } }, centre);
}

/**
 * The accessors of what was baked at each vertex, `values` interleaved per vertex as light's three then AO's four, of
 * those baked: one view, stored as `BAKED_VALUES`, of an accessor per kind, which glTF's types of at most four
 * components need.
 */
function bakedAttributes(writer: GltfWriter, values: Float32Array | null, vertices: number, names: { light: string; ao: string }): Record<string, number> {
  if (!values) return {};
  const channels = values.length / vertices;
  const stride = channels * 4;
  const { view } = writer.vertices(values, vertices, stride, BAKED_VALUES);
  const accessor = (byteOffset: number, type: "VEC3" | "VEC4") =>
    writer.accessor({ bufferView: view, byteOffset, componentType: COMPONENT.FLOAT, count: vertices, type });
  // Light's three come first where it was baked, as `channelsOf` orders them.
  if (channels === 7) return { [names.light]: accessor(0, "VEC3"), [names.ao]: accessor(12, "VEC4") };
  return channels === 3 ? { [names.light]: accessor(0, "VEC3") } : { [names.ao]: accessor(0, "VEC4") };
}

/**
 * `batch` with its triangles grouped by material and reflection probe, in the order of their IDs, and each group's in
 * the order a GPU's vertex cache reuses most, its vertices in the order they are first drawn, those it draws only:
 * meshoptimizer's codecs store such a batch in fewer bytes. A group's vertices are its own, so each is reordered alone.
 */
function grouped(batch: BatchData): { batch: BatchData; ranges: { material: number; probe: number; start: number; count: number }[] } {
  const { materialId: ids, probe: probes } = batch;
  const triangles = batch.index.length / 3;
  const groups = new Map<string, { material: number; probe: number; triangles: number[] }>();
  for (let t = 0; t < triangles; t++) {
    const vertex = batch.index[3 * t];
    const [material, probe] = [ids?.[vertex] ?? 0, probes?.[vertex] ?? NO_PROBE];
    let group = groups.get(`${material} ${probe}`);
    if (!group) groups.set(`${material} ${probe}`, (group = { material, probe, triangles: [] }));
    group.triangles.push(t);
  }
  const index = new Uint32Array(batch.index.length);
  const from: number[] = [];
  const ranges: { material: number; probe: number; start: number; count: number }[] = [];
  let start = 0;
  for (const group of [...groups.values()].sort((a, b) => a.material - b.material || a.probe - b.probe)) {
    const source = new Uint32Array(group.triangles.length * 3);
    group.triangles.forEach((t, i) => source.set(batch.index.subarray(3 * t, 3 * t + 3), 3 * i));
    const local = source.slice();
    const [remap, count] = MeshoptEncoder.reorderMesh(local, true, true);
    const offset = from.length;
    for (const vertex of source) from[offset + remap[vertex]] = vertex;
    from.length = offset + count;
    index.set(
      local.map((v) => v + offset),
      start,
    );
    ranges.push({ material: group.material, probe: group.probe, start, count: local.length });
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

// Lossy WebP subsamples chroma, erasing fine stripes and corrupting normal maps.
// Keep textures that fit a WebP palette lossless, including transparent texels.
function fitsPalette(pixels: Uint8Array): boolean {
  const colors = new Set<number>();
  const view = new DataView(pixels.buffer, pixels.byteOffset, pixels.byteLength);
  for (let i = 0; i < pixels.byteLength; i += 4) {
    colors.add(view.getUint32(i));
    if (colors.size > 256) return false;
  }
  return true;
}
