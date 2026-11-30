import type { MaterialData, SamplerData } from "@drawcall/merge";
import { MeshoptDecoder } from "meshoptimizer/decoder";
import { MeshoptEncoder } from "meshoptimizer/encoder";
import { approximatedOf, gltfMaterialOf, gltfSamplerOf } from "./material.ts";
import {
  BIN,
  COMPONENT,
  EXTENSION,
  MESHOPT,
  type MaterialExtension,
  type RootExtension,
  type TextureExtension,
  type Encoding,
  type GltfAccessor,
  type GltfMaterial,
  type Meshopt,
  type MergedGltf,
} from "./schema.ts";

const WIDTH = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 } as const;

/**
 * Builds a merged mesh's glTF by hand rather than through a glTF library, since it stores vertex arrays through
 * meshoptimizer's filters at bit depths of its own choosing (see `Encoding`), which libraries pick for themselves. Its
 * binary file holds the compressed buffer views and embedded images; the uncompressed views live in a fallback buffer
 * of no bytes, as KHR_meshopt_compression lays them out. Every index it returns is that of the object it added.
 * meshoptimizer's encoder and decoder must be ready.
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

  /**
   * A buffer view of `count` vertices of float `values`, `stride` bytes each, kept to `bits` of mantissa by the
   * exponential filter, one exponent shared by a vertex's values, for accessors of parts of a vertex each.
   */
  vertices(values: Float32Array, count: number, stride: number, bits: number): number {
    const filtered = MeshoptEncoder.encodeFilterExp(values, count, stride, bits);
    return this.compressed(encodeVertices(filtered, count, stride), count, stride, "ATTRIBUTES", "EXPONENTIAL");
  }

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

  /**
   * An accessor of a vertex attribute, `array` as `encoding` stores it; one of floats gets the bounds of its values as
   * they decode, as glTF asks of positions.
   */
  attribute(array: Float32Array | Uint8Array | Uint16Array, { type, componentType, normalized, filter, bits = 0 }: Encoding): number {
    const width = WIDTH[type];
    const count = array.length / width;
    const stride = filter === "OCTAHEDRAL" ? 4 : width * array.BYTES_PER_ELEMENT;
    // Normals and tangents of bytes are KHR_mesh_quantization's.
    if (filter === "OCTAHEDRAL") this.use("KHR_mesh_quantization", true);
    // Filters take floats; unfiltered components are stored as they are.
    const filtered = !(array instanceof Float32Array)
      ? bytes(array)
      : filter === "OCTAHEDRAL"
        ? MeshoptEncoder.encodeFilterOct(widened(array, count, width), count, 4, bits)
        : MeshoptEncoder.encodeFilterExp(array, count, stride, bits);
    const data = encodeVertices(filtered, count, stride);
    const accessor: GltfAccessor = { bufferView: this.compressed(data, count, stride, "ATTRIBUTES", filter), componentType, count, type };
    if (normalized) accessor.normalized = true;
    if (componentType === COMPONENT.FLOAT) {
      const decoded = new Uint8Array(count * stride);
      MeshoptDecoder.decodeGltfBuffer(decoded, count, stride, data, "ATTRIBUTES", filter);
      Object.assign(accessor, bounds(decoded, width, stride / 4));
    }
    return this.accessor(accessor);
  }

  /** A WebP image: a file stored in the binary file, or one at `uri`, relative to the glTF. */
  image(source: Uint8Array | string): number {
    this.use("EXT_texture_webp", true);
    return this.images.push(typeof source === "string" ? { uri: source } : { bufferView: this.embed(source), mimeType: "image/webp" }) - 1;
  }

  /** A buffer view of `file` as it is, in the binary file. */
  embed(file: Uint8Array): number {
    return this.bufferViews.push({ buffer: 0, byteOffset: this.append(file), byteLength: file.byteLength }) - 1;
  }

  /**
   * A texture `name` of WebP image `image` sampled by `sampler`, through EXT_texture_webp, the only source glTF gives
   * it, with its DRAWCALL_merged `extension`.
   */
  texture(image: number, sampler: SamplerData, name: string, extension: TextureExtension): number {
    const index = this.samplers.push(gltfSamplerOf(sampler)) - 1;
    return this.textures.push({ name, sampler: index, extensions: { EXT_texture_webp: { source: image }, [EXTENSION]: extension } }) - 1;
  }

  /**
   * Table row `row` as `gltfMaterialOf` writes it, with its sides and blending, and in its DRAWCALL_merged extension its
   * shadow flags and what the glTF material reads back otherwise.
   */
  material(row: MaterialData, look: Pick<GltfMaterial, "doubleSided" | "alphaMode">): number {
    const { json, extensions: used } = gltfMaterialOf(row);
    for (const name of used) this.use(name);
    const extension: MaterialExtension = { castShadow: row.castShadow, receiveShadow: row.receiveShadow, ...approximatedOf(row, json) };
    // An alpha-tested material stays one, whatever blending the draw gives it.
    return this.materials.push({ ...look, ...json, extensions: { ...json.extensions, [EXTENSION]: extension } }) - 1;
  }

  /** A node at `translation` of `mesh`. */
  node(mesh: MergedGltf["meshes"][number], translation: number[]): void {
    this.nodes.push({ mesh: this.meshes.push(mesh) - 1, translation });
  }

  /**
   * The glTF as separate files: its JSON, with the root's extension `root`, which names the binary file at `BIN`,
   * relative to it, and that file.
   */
  gltf(root: RootExtension): { json: Uint8Array; bin: Uint8Array } {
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
      buffers: [
        { uri: BIN, byteLength: this.length },
        { byteLength: this.fallback, extensions: { [MESHOPT]: { fallback: true } } },
      ],
    };
    // Empty top-level arrays are invalid glTF; empty values within, such as in userData, stay.
    const fields = Object.entries(json).filter(([, value]) => !Array.isArray(value) || value.length > 0);
    const bin = new Uint8Array(this.length);
    let offset = 0;
    for (const chunk of this.chunks) {
      bin.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return { json: new TextEncoder().encode(JSON.stringify(Object.fromEntries(fields))), bin };
  }

  /** Declares extension `name`, which a reader that lacks it must refuse where it is `required`. */
  private use(name: string, required = false): void {
    this.used.add(name);
    if (required) this.required.add(name);
  }

  /** Appends `bytes` to the binary file at a multiple of 4, returning its offset. */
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

/** `count` vertices of `stride` bytes compressed by meshoptimizer's vertex codec, version 1. */
const encodeVertices = (data: Uint8Array, count: number, stride: number) => MeshoptEncoder.encodeGltfBuffer(data, count, stride, "ATTRIBUTES", 1);

/** The bounds of the first `width` floats of every `stride` floats of `data`. */
function bounds(data: Uint8Array, width: number, stride: number): { min: number[]; max: number[] } {
  const floats = new Float32Array(data.buffer, data.byteOffset, data.byteLength / 4);
  const min = new Array<number>(width).fill(Infinity);
  const max = new Array<number>(width).fill(-Infinity);
  for (let i = 0; i < floats.length; i += stride)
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

/** Three-component `vectors` as four, as the octahedral filter reads them, or four as they are. */
function widened(vectors: Float32Array, count: number, width: number): Float32Array {
  if (width === 4) return vectors;
  const out = new Float32Array(count * 4);
  for (let v = 0; v < count; v++) out.set(vectors.subarray(3 * v, 3 * v + 3), 4 * v);
  return out;
}
