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
  batches: DrawnBatch[];
  baked: Baked | null;
}

/**
 * What was baked over a merged mesh, which batches take from the baked map at their `bakedUv` or at their vertices as
 * `baked`: outside, ambient occlusion, from 0 (occluded) to 1 (open), in a table texture, by its index into `textures`;
 * inside, light, in an HDR map of its own (see `LightMap`). The map is null where every batch takes its values at its vertices.
 */
export type Baked = { kind: "ao"; map: number | null } | { kind: "light"; map: LightMap | null };

/**
 * An inside's baked light, `width`×`height` in rows from v = 0, as RGBA half floats: the sky light reaching each point
 * under a sky of unit irradiance, then the lamps' irradiance, red, green and blue, in three's units of a light's
 * colour times its intensity.
 */
export interface LightMap {
  width: number;
  height: number;
  texels: Uint16Array<ArrayBuffer>;
}

/**
 * What a bake reads besides the batches: per batch the share of each triangle that alpha testing keeps, or null for
 * one of whole triangles; per material ID its mean diffuse colour, linear, which light bounces off; and the lights.
 */
export interface BakeInput {
  batches: BatchData[];
  coverage: (Float32Array | null)[];
  albedo: [number, number, number][];
  lights: LightData[];
}

/** A point or spot light in world space, as a bake traces it: three's colour times intensity, distance and decay. */
export interface LightData {
  position: number[];
  color: number[];
  distance: number;
  decay: number;
  /** For a spot light the way it points and the cosines of its outer and inner cone; for a point light [-2, -1]. */
  direction: number[];
  cone: number[];
}

/**
 * What a bake makes besides the batches: AO or light, as `Baked` describes, per channel, and the map of the batches
 * with `bakedUv`, `width`×`height`, its sides multiples of 4, as block compression needs, or null for none.
 */
export interface BakedMap {
  kind: Baked["kind"];
  map: {
    width: number;
    height: number;
    /**
     * Its mip levels' texels, channels interleaved, from the finest down to 1×1, the finest few averaging every chart
     * apart from the others; light's finest alone, seen up close.
     */
    levels: Float32Array[];
  } | null;
}

/** The values per vertex and texel of what is baked: AO, or sky light and lamplight, red, green and blue. */
export const channelsOf = (kind: Baked["kind"]): number => (kind === "ao" ? 1 : 4);

/** One table row: a source material with the shadow flags of the meshes that used it. */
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
  /** The mip levels it draws with: its first alone, every level down to 1×1, or the baked map's. */
  levels: number;
  /** Whether every texel's alpha is 1, which encodes faster. */
  opaque: boolean;
  /**
   * The RGBA8 texels of its first levels, or the bitmaps a page decoded them to: its first alone, which the GPU
   * averages the rest from, or every level of the baked map.
   */
  pixels: (Uint8Array<ArrayBuffer> | ImageBitmap)[];
}

/** A merged mesh as built, its textures as images that are block-compressed for the GPU that draws them. */
export type BakedData = Omit<MergedData, "format" | "textures" | "batches"> & { batches: BatchData[]; images: TextureImage[] };

/**
 * What one draw draws with: the table, under pipeline state of its own, or a material kept as it was, as its JSON,
 * with whether its meshes cast and receive shadows; table materials carry those per material.
 */
export type BatchMaterial = { state: Record<string, number | boolean> } | { kept: MaterialJSON; castShadow: boolean; receiveShadow: boolean };

/** A batch's vertex arrays, in the order they are stored. */
export const VERTEX_ARRAYS = ["position", "normal", "tangent", "uv", "color", "materialId", "bakedUv", "bakedBackUv", "baked", "bakedBack"] as const;
export type VertexArray = (typeof VERTEX_ARRAYS)[number];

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
  /** Each vertex's place in the baked map, normalized: 0 to 65535 for 0 to 1, for table batches that sample it. */
  bakedUv: Uint16Array | null;
  /** Each vertex's place in the baked map for the back, normalized, for double-sided table batches with charts. */
  bakedBackUv: Uint16Array | null;
  /** Each vertex's baked values, its front's, as many as `channelsOf` gives, for table batches baked at their vertices. */
  baked: Float32Array | null;
  /** Each vertex's baked values of its back, for double-sided ones. */
  bakedBack: Float32Array | null;
  index: Uint32Array;
  /** The point positions are relative to: the origin as built, the centre of the batch's bounds as stored. */
  origin: number[];
}

/**
 * A batch as drawn: as built, or as stored, whose normals and tangents decode to four signed bytes each, as the GPU
 * draws them.
 */
export type DrawnBatch = Omit<BatchData, "normal" | "tangent"> & { normal: Float32Array | Int8Array; tangent: Float32Array | Int8Array | null };

/** `batch` on new vertices, drawn by `index`: vertex i takes the arrays of source vertex `from[i]`. */
export function rebatch(batch: BatchData, index: Uint32Array, from: ArrayLike<number>): BatchData {
  const vertices = batch.position.length / 3;
  const gather = <T extends Float32Array | Uint16Array | Uint8Array>(source: T, make: (length: number) => T): T => {
    const size = source.length / vertices;
    const out = make(from.length * size);
    for (let v = 0; v < from.length; v++) out.set(source.subarray(from[v] * size, from[v] * size + size), v * size);
    return out;
  };
  const [floats, shorts, bytes] = [(n: number) => new Float32Array(n), (n: number) => new Uint16Array(n), (n: number) => new Uint8Array(n)];
  return {
    ...batch,
    position: gather(batch.position, floats),
    normal: gather(batch.normal, floats),
    tangent: batch.tangent && gather(batch.tangent, floats),
    uv: batch.uv && gather(batch.uv, floats),
    color: batch.color && gather(batch.color, bytes),
    materialId: batch.materialId && gather(batch.materialId, shorts),
    bakedUv: batch.bakedUv && gather(batch.bakedUv, shorts),
    bakedBackUv: batch.bakedBackUv && gather(batch.bakedBackUv, shorts),
    baked: batch.baked && gather(batch.baked, floats),
    bakedBack: batch.bakedBack && gather(batch.bakedBack, floats),
    index,
  };
}
