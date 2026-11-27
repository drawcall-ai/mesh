import type { MaterialJSON } from "three/webgpu";

// A merged mesh as built, stored and assembled: batches of world-space geometry, the material table their vertices
// index, and the table's textures.

/** The texture slots of a table material: base colour, normal, packed occlusion-roughness-metalness, emission. */
export const SLOTS = ["map", "normalMap", "ormMap", "emissiveMap"] as const;
export type Slot = (typeof SLOTS)[number];

/** Whether a slot's texels are sRGB-encoded colour, as opposed to linear data. */
export const SRGB: Record<Slot, boolean> = { map: true, normalMap: false, ormMap: false, emissiveMap: true };

/** The GPU block formats table textures are drawn in: every WebGPU adapter samples BC7 or else ASTC 4x4. */
export type BlockFormat = "bc7" | "astc";

/** The block format a GPU of these features samples. */
export const blockFormatOf = (features: ReadonlySet<string>): BlockFormat => (features.has("texture-compression-bc") ? "bc7" : "astc");

export interface MergedData {
  /** The block format of every table texture. */
  format: BlockFormat;
  /** The material table, by material ID. */
  materials: MaterialData[];
  textures: TextureData[];
  batches: BatchData[];
  /** Index into `textures` of the AO map, which batches with `aoUv` and `ao` sample, if any. */
  aoMap: number | null;
}

/**
 * Ambient occlusion over a merged mesh's surfaces as baked: a `width`×`height` map of a byte per texel, 0 (occluded)
 * to 255 (open), in rows from v = 0, which table materials apply to indirect light. Its sides are multiples of four
 * times its coarsest level's texel, so that every level is whole 4x4 blocks.
 */
export interface AOMapData {
  width: number;
  height: number;
  /** Its mip levels' texels, from the finest, each level averaging every chart apart from the others. */
  levels: Uint8Array[];
}

/** One table row: a source material with the shadow flags of the meshes that used it, on one side for a normal-mapped one. */
export interface MaterialData {
  name: string;
  /** The source material's `userData`, which must be JSON. */
  userData: Record<string, unknown>;
  color: [number, number, number];
  opacity: number;
  roughness: number;
  metalness: number;
  /** `emissive` times `emissiveIntensity`. */
  emissive: [number, number, number];
  normalScale: [number, number];
  aoMapIntensity: number;
  /** The physical material's specular reflection: index of refraction, intensity and colour, which give F0 and F90. */
  ior: number;
  specularIntensity: number;
  specularColor: [number, number, number];
  alphaTest: number;
  castShadow: boolean;
  receiveShadow: boolean;
  /** A texture per slot that any material of the table uses: its own, or a default that leaves the factors as they are. */
  maps: Partial<Record<Slot, MapData>>;
}

export interface MapData {
  /** Index into `MergedData.textures`. */
  texture: number;
  /** The uv transform, `Matrix3.elements` 0, 3, 6 and 1, 4, 7: u' = t0 u + t1 v + t2, v' = t3 u + t4 v + t5. */
  transform: [number, number, number, number, number, number];
}

/** The sampler a texture asks for, as three's constants. */
export interface SamplerData {
  wrapS: number;
  wrapT: number;
  magFilter: number;
  minFilter: number;
  anisotropy: number;
}

/** A table texture, `width`×`height` in rows from v = 0, sRGB-encoded colour or linear data. */
export interface TextureData {
  /** What the texture holds, for errors: its sources' names. */
  name: string;
  srgb: boolean;
  width: number;
  height: number;
  /** Its channels: four, or one, which BC4 holds where the table's format is BC7, and ASTC 4x4 as grey otherwise. */
  channels: 1 | 4;
  sampler: SamplerData;
  /** The blocks of its mip levels: the first alone, or every level down to 1×1 where three gave its sources levels. */
  levels: Uint8Array[];
}

/**
 * A table texture as baked, before block compression for a GPU: RGBA8 texels, `width`×`height` in rows from v = 0, for
 * each mip level it is given.
 */
export interface TextureImage extends Omit<TextureData, "levels"> {
  /** The mip levels it draws with: its first alone, every level down to 1×1, or the AO map's. */
  levels: number;
  /** Whether every texel's alpha is 1, which encodes faster. */
  opaque: boolean;
  /**
   * The RGBA8 texels of its first levels, or the bitmaps a page decoded them to: its first alone, which the GPU
   * averages the rest from, or every level of the AO map.
   */
  pixels: (Uint8Array<ArrayBuffer> | ImageBitmap)[];
}

/** A merged mesh as built, its textures as images that are block-compressed for the GPU that draws them. */
export type BakedData = Omit<MergedData, "format" | "textures"> & { images: TextureImage[] };

/**
 * What one draw draws with: the table, under pipeline state of its own, or a material kept as it was, as its JSON,
 * with whether its meshes cast and receive shadows; table materials carry those per material.
 */
export type BatchMaterial = { state: Record<string, number | boolean> } | { kept: MaterialJSON; castShadow: boolean; receiveShadow: boolean };

/** A batch's vertex arrays, in the order they are stored, with each one's components per vertex. */
export const VERTEX_ARRAYS = [
  ["position", 3],
  ["normal", 3],
  ["tangent", 4],
  ["uv", 2],
  ["color", 4],
  ["materialId", 1],
  ["aoUv", 2],
  ["ao", 1],
] as const;
export type VertexArray = (typeof VERTEX_ARRAYS)[number][0];

/** The components per vertex of vertex array `name`. */
export function itemSize(name: VertexArray): number {
  for (const [array, size] of VERTEX_ARRAYS) if (array === name) return size;
  throw new Error(`@drawcall/mesh: no vertex array ${name}`);
}

export interface BatchData {
  material: BatchMaterial;
  position: Float32Array;
  normal: Float32Array;
  /** Tangents with their handedness in w, for a batch of normal-mapped parts that have them. */
  tangent: Float32Array | null;
  uv: Float32Array | null;
  /** RGBA vertex colours, normalized: 0 to 255 for 0 to 1. */
  color: Uint8Array | null;
  /** Each vertex's material ID, for table batches. */
  materialId: Uint16Array | null;
  /** Each vertex's place in the AO map, normalized: 0 to 65535 for 0 to 1, for table batches that sample it. */
  aoUv: Uint16Array | null;
  /**
   * Each vertex's AO, normalized: 0 to 255 for 0 to 1, which multiplies the AO map's, for table batches that sample
   * it: a triangle's AO is either at its corners, its place in the map open, or in the map, its corners at 1.
   */
  ao: Uint8Array | null;
  index: Uint32Array;
}

/** `batch` on new vertices, drawn by `index`: vertex i takes the arrays of source vertex `from[i]`. */
export function rebatch(batch: BatchData, index: Uint32Array, from: ArrayLike<number>): BatchData {
  const gather = <T extends Float32Array | Uint16Array | Uint8Array>(name: VertexArray, source: T, make: (length: number) => T): T => {
    const size = itemSize(name);
    const out = make(from.length * size);
    for (let v = 0; v < from.length; v++) out.set(source.subarray(from[v] * size, from[v] * size + size), v * size);
    return out;
  };
  const [floats, shorts, bytes] = [(n: number) => new Float32Array(n), (n: number) => new Uint16Array(n), (n: number) => new Uint8Array(n)];
  return {
    ...batch,
    position: gather("position", batch.position, floats),
    normal: gather("normal", batch.normal, floats),
    tangent: batch.tangent && gather("tangent", batch.tangent, floats),
    uv: batch.uv && gather("uv", batch.uv, floats),
    color: batch.color && gather("color", batch.color, bytes),
    materialId: batch.materialId && gather("materialId", batch.materialId, shorts),
    aoUv: batch.aoUv && gather("aoUv", batch.aoUv, shorts),
    ao: batch.ao && gather("ao", batch.ao, bytes),
    index,
  };
}
