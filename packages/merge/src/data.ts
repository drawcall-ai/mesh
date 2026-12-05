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
  /** Whether the source gave a list of parts, rather than one object, which is one part. */
  listed: boolean;
  /** The block format of every table texture. */
  format: BlockFormat;
  /** The material table, by material ID. */
  materials: MaterialData[];
  textures: TextureData[];
  batches: DrawnBatch[];
  /** Per part of the source, in order, what was baked over its batches. */
  baked: Baked[];
  /** The maps of what was baked, which parts that hold it alike share. */
  maps: BakedMaps[];
  /** The reflection probes, and their baked cubemaps once captured. */
  probes: Probes | null;
}

/**
 * What was baked over a part, which its batches take from its maps at their `bakedUv` or at their vertices as
 * `baked`: `light`, the irradiance of the source's lights, red, green and blue, in three's units of a light's colour
 * times its intensity; then `ao`, the share of a uniform sky's irradiance that reaches a point, directly or off the
 * surfaces, from 0 to 1 (open), and its bent direction, the mean of the directions that light leaves the scene by, in
 * the merged mesh's space, whose length, up to 1, is how alike they are; each where it was baked. Its maps are an
 * index into `MergedData.maps`, which hold both where it was baked, or null where every batch takes its values at its
 * vertices.
 */
export interface Baked {
  light: boolean;
  ao: boolean;
  maps: number | null;
}

/** What a part over which nothing was baked has. */
export const UNBAKED: Baked = { light: false, ao: false, maps: null };

/**
 * The maps of what was baked, `width`×`height` in rows from v = 0: the light as RGB9E5 shared-exponent floats, which
 * keep nine bits of the brightest channel in four bytes, and AO's occlusion as half floats, which keep the few percent
 * a room gets through its windows as finely as daylight; each where it was baked. AO's bent direction is a table
 * texture, by its index into `textures`, of its x, y and z, each from -1 at 0 to 1 at 1.
 */
export interface BakedMaps {
  width: number;
  height: number;
  light: Uint32Array<ArrayBuffer> | null;
  occlusion: Uint16Array<ArrayBuffer> | null;
  bent: number | null;
}

/**
 * Reflection probes: per probe its box, [min x, y, z, max x, y, z], and where it captures from, [x, y, z], in world
 * space; and once captured, every probe's two cubemaps, prefiltered by roughness as three's PMREMGenerator does, `size`
 * texels square at its first level stored, which is level `skip` of the prefiltered chain of `lods + 1` levels: per
 * probe and stored level twelve faces in WebGPU's order, RGBA half floats, six of the merged mesh lit by its baked
 * light alone, then six of it lit by a uniform sky of irradiance 1 through its AO, its openings showing that sky.
 */
export interface Probes {
  boxes: number[][];
  positions: number[][];
  faces: { size: number; skip: number; lods: number; levels: Uint16Array<ArrayBuffer>[][] } | null;
}

/**
 * What a bake reads: per part its batches and per batch the share of each triangle that alpha testing keeps, or
 * null for one of whole triangles; per material ID its mean diffuse colour, linear, which light bounces off, by a
 * triangle's vertex colours where it has them, and its mean emitted radiance, linear, in three's units of an emissive
 * colour times its intensity, which lights the others; and the lamps.
 */
export interface BakeInput {
  parts: {
    /** The part as errors name it. */
    name: string;
    /** Its root's `userData.bake`, unchecked: how it holds what is baked over it, in place of the load's options. */
    bake: unknown;
    batches: BatchData[];
    coverage: (Float32Array | null)[];
  }[];
  albedo: [number, number, number][];
  emission: [number, number, number][];
  lights: LightData[];
}

/** A point or spot light in world space, as a bake traces it: three's colour times intensity, distance and decay. */
export interface LightData {
  /** The light's name, or its type and uuid for one without, by which errors name it. */
  name: string;
  position: number[];
  color: number[];
  distance: number;
  decay: number;
  /** For a spot light the way it points and the cosines of its outer and inner cone; for a point light [-2, -1]. */
  direction: number[];
  cone: number[];
  /** How far across the lamp is, in the scene's units, which softens its shadows, or null for the bake's own size. */
  size: number | null;
}

/**
 * What a bake makes: per part its batches, baked over, and what was baked into them, as `Baked` describes; and the
 * maps, one per group of parts that hold alike, which their batches' `bakedUv` place them in, `width`×`height`, its
 * sides multiples of 4, as block compression needs: per texel the light's three channels and AO's four, occlusion and
 * the bent direction, of those baked.
 */
export interface BakeOutput {
  parts: { batches: BatchData[]; baked: Baked }[];
  maps: {
    light: boolean;
    ao: boolean;
    width: number;
    height: number;
    /** Its texels, channels interleaved, in rows from v = 0. */
    texels: Float32Array;
  }[];
}

/**
 * The values per vertex and texel of what is baked: light's red, green and blue, then AO's occlusion and bent
 * direction, of those baked.
 */
export const channelsOf = ({ light, ao }: { light: boolean; ao: boolean }): number => (light ? 3 : 0) + (ao ? 4 : 0);

/** A vertex's `probe` where its triangle took no probe. */
export const NO_PROBE = 0xffff;

/** A standard material as a table row and a glTF material hold it: its factors and the textures of its slots. */
export interface StandardData {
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
  /** Its texture per slot, of those it has. */
  maps: Partial<Record<Slot, MapData>>;
}

/** One table row: a source material with the shadow flags of the meshes that used it. */
export interface MaterialData extends StandardData {
  castShadow: boolean;
  receiveShadow: boolean;
}

export interface MapData {
  /** The index of its texture. */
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
  sampler: SamplerData;
  /** The blocks of its mip levels: the first alone, or every level down to 1×1 where three gave its sources levels. */
  levels: Uint8Array[];
}

/** All of a table texture before block compression for a GPU but its texels. */
export interface TextureHeader extends Omit<TextureData, "levels"> {
  /** The mip levels it draws with: its first alone, or every level down to 1×1, which the GPU averages from the first. */
  levels: number;
  /** Whether every texel's alpha is 1, which encodes faster. */
  opaque: boolean;
}

/** A table texture as baked, with its texels. */
export interface TextureImage extends TextureHeader {
  /** Its first level's RGBA8 texels, `width`×`height` in rows from v = 0. */
  pixels: Uint8Array<ArrayBuffer>;
}

/** A merged mesh as built, its textures as images that are block-compressed for the GPU that draws them. */
export type BuiltData = Omit<MergedData, "format" | "textures" | "batches"> & { batches: BatchData[]; images: TextureImage[] };

/**
 * What one draw draws with: the table, under pipeline state of its own, or a material kept as it was, as its JSON,
 * with whether its meshes cast and receive shadows; table materials carry those per material.
 */
export type BatchMaterial = { state: Record<string, number | boolean> } | { kept: MaterialJSON; castShadow: boolean; receiveShadow: boolean };

export interface BatchData {
  /** The part of the source it draws, by its index into `MergedData.baked`. */
  part: number;
  material: BatchMaterial;
  position: Float32Array;
  normal: Float32Array;
  /** Tangents with their handedness in w, for a batch of normal-mapped pieces that have them. */
  tangent: Float32Array | null;
  uv: Float32Array | null;
  /** RGBA vertex colours, normalized: 0 to 255 for 0 to 1. */
  color: Uint8Array | null;
  /** Each vertex's material ID, for table batches. */
  materialId: Uint16Array | null;
  /**
   * Each vertex's reflection probe, by its index into `Probes.boxes`, or `NO_PROBE`: its triangle's, which its vertices
   * share; for table batches with a triangle that took a probe.
   */
  probe: Uint16Array | null;
  /** Each vertex's place in the baked map, normalized: 0 to 65535 for 0 to 1, for table batches that sample it. */
  bakedUv: Uint16Array | null;
  /** Each vertex's place in the baked map for the back, normalized, for double-sided table batches with charts. */
  bakedBackUv: Uint16Array | null;
  /**
   * Each vertex's baked values, its front's, as many as `channelsOf` gives, for table batches with meshes baked at their
   * vertices; -1 for a vertex that takes the baked map's.
   */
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
    probe: batch.probe && gather(batch.probe, shorts),
    bakedUv: batch.bakedUv && gather(batch.bakedUv, shorts),
    bakedBackUv: batch.bakedBackUv && gather(batch.bakedBackUv, shorts),
    baked: batch.baked && gather(batch.baked, floats),
    bakedBack: batch.bakedBack && gather(batch.bakedBack, floats),
    index,
  };
}
