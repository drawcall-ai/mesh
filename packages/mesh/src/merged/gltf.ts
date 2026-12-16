import type { MaterialData, TextureHeader } from "@drawcall/merge";
import { MeshoptDecoder } from "meshoptimizer/decoder";
import { MeshoptEncoder } from "meshoptimizer/encoder";
import { gltfMaterialOf, gltfSamplerOf } from "./material.ts";
import {
  COMPONENT,
  EXTENSION,
  GLB,
  MESHOPT,
  type RootExtension,
  type Encoding,
  type GltfAccessor,
  type GltfMaterial,
  type Meshopt,
  type MergedGltf,
} from "./schema.ts";

const WIDTH = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 } as const;

/**
 * Builds a merged mesh's GLB by hand rather than through a glTF library, which writes a GLB only of a document it
 * compresses itself, picking meshoptimizer's filters and bit depths, writing no interleaved views, and writing
 * EXT_meshopt_compression rather than KHR_meshopt_compression: it stores vertex arrays at bit depths of its own choosing
 * (see `Encoding`), and a vertex's baked values in one view. Its binary chunk holds the compressed buffer views and the
 * images; the uncompressed views live in a fallback buffer of no bytes, as KHR_meshopt_compression lays them out. Every
 * index it returns is that of the object it added. meshoptimizer's encoder and decoder must be ready.
 */
export class GltfWriter {
  private readonly bufferViews: MergedGltf["bufferViews"] = [];
  private readonly accessors: GltfAccessor[] = [];
  private readonly images: NonNullable<MergedGltf["images"]> = [];
  private readonly samplers: NonNullable<MergedGltf["samplers"]> = [];
  private readonly textures: NonNullable<MergedGltf["textures"]> = [];
  private readonly materials: NonNullable<MergedGltf["materials"]> = [];
  private readonly meshes: MergedGltf["meshes"] = [];
  private readonly nodes: MergedGltf["nodes"] = [];
  private readonly chunks: Uint8Array[] = [];
  private length = 0;
  private fallback = 0;
  private readonly used = new Set<string>();
  private readonly required = new Set<string>();

  /** Accessors of triangles' vertex indices, one view of `index`, an accessor per range of it. */
  indices(index: Uint32Array, ranges: { start: number; count: number }[]): number[] {
    const view = this.compressed(MeshoptEncoder.encodeGltfBuffer(bytes(index), index.length, 4, "TRIANGLES"), index.length, 4, "TRIANGLES");
    return ranges.map(({ start, count }) =>
      this.accessor({ bufferView: view, ...(start > 0 && { byteOffset: start * 4 }), componentType: COMPONENT.UNSIGNED_INT, count, type: "SCALAR" }),
    );
  }

  accessor(accessor: GltfAccessor): number {
    return this.accessors.push(accessor) - 1;
  }

  /** An accessor of a vertex attribute, `array` as `encoding` stores it. */
  attribute(array: Float32Array | Uint8Array | Uint16Array, encoding: Encoding): number {
    const { type, componentType, normalized, filter, bounds } = encoding;
    const width = WIDTH[type];
    const count = array.length / width;
    const stride = filter === "OCTAHEDRAL" ? 4 : width * array.BYTES_PER_ELEMENT;
    const { view, data } = this.vertices(array, count, stride, encoding);
    const accessor: GltfAccessor = { bufferView: view, componentType, count, type };
    if (normalized) accessor.normalized = true;
    if (bounds) {
      const decoded = new Uint8Array(count * stride);
      MeshoptDecoder.decodeGltfBuffer(decoded, count, stride, data, "ATTRIBUTES", filter);
      Object.assign(accessor, boundsOf(new Float32Array(decoded.buffer), width));
    }
    return this.accessor(accessor);
  }

  /**
   * A buffer view of `count` vertices of `array`, `stride` bytes each, stored through `encoding`'s filter, for accessors
   * of the whole or of parts of a vertex each, and its bytes as meshoptimizer compressed them.
   */
  vertices(
    array: Float32Array | Uint8Array | Uint16Array,
    count: number,
    stride: number,
    { filter, bits = 0 }: Pick<Encoding, "filter" | "bits">,
  ): { view: number; data: Uint8Array } {
    // Normals and tangents of bytes are KHR_mesh_quantization's.
    if (filter === "OCTAHEDRAL") this.use("KHR_mesh_quantization", true);
    // Filters take floats; unfiltered components are stored as they are.
    const filtered = !(array instanceof Float32Array)
      ? bytes(array)
      : filter === "OCTAHEDRAL"
        ? MeshoptEncoder.encodeFilterOct(widened(array, count), count, 4, bits)
        : MeshoptEncoder.encodeFilterExp(array, count, stride, bits);
    // meshoptimizer's vertex codec, version 1.
    const data = MeshoptEncoder.encodeGltfBuffer(filtered, count, stride, "ATTRIBUTES", 1);
    return { view: this.compressed(data, count, stride, "ATTRIBUTES", filter), data };
  }

  /** An image of WebP `file`, in the binary chunk. */
  image(file: Uint8Array): number {
    const bufferView = this.bufferViews.push({ buffer: 0, byteOffset: this.append(file), byteLength: file.byteLength }) - 1;
    return this.images.push({ bufferView, mimeType: "image/webp" }) - 1;
  }

  /**
   * A texture of WebP image `image` through EXT_texture_webp, the only source glTF gives it, its data `extension` in
   * DRAWCALL_merged.
   */
  texture(image: number, extension: TextureHeader): number {
    this.use("EXT_texture_webp", true);
    const sampler = this.samplers.push(gltfSamplerOf(extension.sampler)) - 1;
    return this.textures.push({ sampler, extensions: { EXT_texture_webp: { source: image }, [EXTENSION]: extension } }) - 1;
  }

  /** Table row `row` as `gltfMaterialOf` writes it, with its sides and blending, and whole in DRAWCALL_merged. */
  material(row: MaterialData, look: Pick<GltfMaterial, "doubleSided" | "alphaMode">): number {
    const { json, extensions: used } = gltfMaterialOf(row);
    for (const name of used) this.use(name);
    // An alpha-tested material stays one, whatever blending the draw gives it.
    return this.materials.push({ ...look, ...json, extensions: { ...json.extensions, [EXTENSION]: row } }) - 1;
  }

  /** A node at `translation` of `mesh`. */
  node(mesh: MergedGltf["meshes"][number], translation: number[]): void {
    this.nodes.push({ mesh: this.meshes.push(mesh) - 1, translation });
  }

  /** The glTF as a GLB, with the root's extension `root`. */
  glb(root: RootExtension): Uint8Array {
    this.use(EXTENSION);
    const json: MergedGltf = {
      asset: { version: "2.0", generator: "@drawcall/mesh" },
      extensionsUsed: [...this.used],
      extensionsRequired: [...this.required],
      extensions: { [EXTENSION]: root },
      scene: 0,
      scenes: [{ nodes: this.nodes.map((_, i) => i) }],
      nodes: this.nodes,
      meshes: this.meshes,
      materials: this.materials,
      textures: this.textures,
      samplers: this.samplers,
      images: this.images,
      accessors: this.accessors,
      bufferViews: this.bufferViews,
      buffers: [{ byteLength: this.length }, { byteLength: this.fallback, extensions: { [MESHOPT]: { fallback: true } } }],
    };
    // Empty top-level arrays are invalid glTF; empty values within, such as in userData, stay.
    const fields = Object.entries(json).filter(([, value]) => !Array.isArray(value) || value.length > 0);
    const text = new TextEncoder().encode(JSON.stringify(Object.fromEntries(fields)));
    // A header, then each chunk's length and type before it, every chunk padded to a multiple of 4: the JSON with spaces.
    const [jsonLength, binLength] = [align(text.byteLength), align(this.length)];
    const glb = new Uint8Array(12 + 8 + jsonLength + 8 + binLength);
    const view = new DataView(glb.buffer);
    view.setUint32(0, GLB.magic, true);
    view.setUint32(4, 2, true);
    view.setUint32(8, glb.byteLength, true);
    view.setUint32(12, jsonLength, true);
    view.setUint32(16, GLB.json, true);
    glb.set(text, 20);
    glb.fill(0x20, 20 + text.byteLength, 20 + jsonLength);
    view.setUint32(20 + jsonLength, binLength, true);
    view.setUint32(24 + jsonLength, GLB.bin, true);
    let offset = 28 + jsonLength;
    for (const chunk of this.chunks) {
      glb.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return glb;
  }

  /** Declares extension `name`, which a reader that lacks it must refuse where it is `required`. */
  private use(name: string, required = false): void {
    this.used.add(name);
    if (required) this.required.add(name);
  }

  /** Appends `bytes` to the binary chunk at a multiple of 4, returning its offset. */
  private append(bytes: Uint8Array): number {
    const start = align(this.length);
    if (start > this.length) this.chunks.push(new Uint8Array(start - this.length));
    this.chunks.push(bytes);
    this.length = start + bytes.byteLength;
    return start;
  }

  /** A view of `count` elements of `stride` bytes in the fallback buffer, its bytes `data` as meshoptimizer compressed them. */
  private compressed(data: Uint8Array, count: number, stride: number, mode: Meshopt["mode"], filter?: Meshopt["filter"]): number {
    this.use(MESHOPT, true);
    const byteLength = count * stride;
    const meshopt: Meshopt = { buffer: 0, byteOffset: this.append(data), byteLength: data.byteLength, byteStride: stride, count, mode };
    if (filter) meshopt.filter = filter;
    const byteOffset = this.fallback;
    this.fallback = align(this.fallback + byteLength);
    const vertex = mode === "ATTRIBUTES";
    const view = { buffer: 1, byteOffset, byteLength, ...(vertex && { byteStride: stride }), target: vertex ? 34962 : 34963 };
    return this.bufferViews.push({ ...view, extensions: { [MESHOPT]: meshopt } }) - 1;
  }
}

/** The bounds of vectors of `width` `floats`. */
function boundsOf(floats: Float32Array, width: number): { min: number[]; max: number[] } {
  const min = new Array<number>(width).fill(Infinity);
  const max = new Array<number>(width).fill(-Infinity);
  for (let i = 0; i < floats.length; i += width)
    for (let k = 0; k < width; k++) {
      min[k] = Math.min(min[k], floats[i + k]);
      max[k] = Math.max(max[k], floats[i + k]);
    }
  return { min, max };
}

const align = (length: number) => Math.ceil(length / 4) * 4;

/** `array`'s bytes. */
function bytes(array: ArrayBufferView): Uint8Array {
  return new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
}

/** `count` three-component `vectors` as four, as the octahedral filter reads them, or four as they are. */
function widened(vectors: Float32Array, count: number): Float32Array {
  if (vectors.length === count * 4) return vectors;
  const out = new Float32Array(count * 4);
  for (let v = 0; v < count; v++) out.set(vectors.subarray(3 * v, 3 * v + 3), 4 * v);
  return out;
}
