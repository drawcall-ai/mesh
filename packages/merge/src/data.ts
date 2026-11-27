import type { MaterialJSON } from "three/webgpu";

// A merged mesh as built, stored and assembled: batches of world-space geometry, the material table their vertices
// index, and the table's textures.

/** The texture slots of a table material: base colour, normal, packed occlusion-roughness-metalness, emission. */
export const SLOTS = ["map", "normalMap", "ormMap", "emissiveMap"] as const;
export type Slot = (typeof SLOTS)[number];

/** Whether a slot's texels are sRGB-encoded colour, as opposed to linear data. */
export const SRGB: Record<Slot, boolean> = { map: true, normalMap: false, ormMap: false, emissiveMap: true };

/** The GPU block formats table textures are stored in: every WebGPU adapter samples BC7 or else ASTC 4x4. */
export const BLOCK_FORMATS = ["bc7", "astc"] as const;
export type BlockFormat = (typeof BLOCK_FORMATS)[number];

/** The block format a GPU of these features samples. */
export const blockFormatOf = (features: ReadonlySet<string>): BlockFormat => (features.has("texture-compression-bc") ? "bc7" : "astc");

export interface MergedData {
  /** The block format of every table texture. */
  format: BlockFormat;
  /** The material table, by material ID. */
  materials: MaterialData[];
  textures: TextureData[];
  batches: BatchData[];
  /** The ambient occlusion that batches with `aoUv` sample, if any. */
  aoMap: AOMapData | null;
}

/**
 * Ambient occlusion over a merged mesh's surfaces: a `size`² map of a byte per texel, 0 (occluded) to 255 (open), in
 * rows from v = 0, which table materials apply to indirect light.
 */
export interface AOMapData {
  size: number;
  texels: Uint8Array;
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

/** A table texture, `size`² in rows from v = 0, sRGB-encoded colour or linear data. */
export interface TextureData {
  /** A source texture's name, for errors. */
  name: string;
  srgb: boolean;
  size: number;
  sampler: SamplerData;
  /** The blocks of its mip levels: the first alone, or every level down to 1² where three gave its sources levels. */
  levels: Uint8Array[];
}

/**
 * What one draw draws with: the table, under pipeline state of its own, or a material kept as it was, as its JSON,
 * with whether its meshes cast and receive shadows; table materials carry those per material.
 */
export type BatchMaterial = { state: Record<string, number | boolean> } | { kept: MaterialJSON; castShadow: boolean; receiveShadow: boolean };

export interface BatchData {
  material: BatchMaterial;
  position: Float32Array;
  normal: Float32Array;
  /** Tangents with their handedness in w, for a batch of normal-mapped parts that have them. */
  tangent: Float32Array | null;
  uv: Float32Array | null;
  /** RGBA vertex colours, normalized: 0 to 65535 for 0 to 1. */
  color: Uint16Array | null;
  /** Each vertex's material ID, for table batches. */
  materialId: Uint16Array | null;
  /** Each vertex's place in the AO map, for table batches that sample it. */
  aoUv: Float32Array | null;
  index: Uint32Array;
}
