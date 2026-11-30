import type { BatchMaterial, Probes, StandardData } from "@drawcall/merge";

// A merged mesh as a glTF of separate files: its JSON, the binary file `BIN` of its geometry and what was baked,
// gzip-compressed, and a WebP file per texture of more than one colour. Its batches are glTF meshes, its table's rows
// glTF materials and its textures WebP glTF textures, with what only a merged mesh has in the DRAWCALL_merged
// extension, which these types lay out:
//
// - on the root, what was baked, its maps' light and occlusion an image file, and the reflection probes, each level of
//   their cubemaps an image file, each in a buffer view;
// - on each mesh, the batch's pipeline state, or the material it keeps as three's JSON;
// - on each material, the shadow flags of its row, and its values where glTF reads back others;
// - on each texture, its mip levels and opacity, and its size, which the raw texels Node decodes its image to lack.
//
// A batch is one node and mesh, its positions relative to the node's translation, with a primitive per material of the
// table, each drawing a range of the batch's triangles, so that a viewer draws every material, and a material ID is
// the material of the primitive that draws a vertex; a kept material's batch has one primitive of no glTF material. What
// was baked at its vertices is in attributes of its own.

export const EXTENSION = "DRAWCALL_merged";

/**
 * The URI of a merged mesh's binary file. The JSON is stored apart from it, so that the textures it names start
 * downloading, decoding and compressing as soon as the small JSON arrives, beside the geometry rather than after it.
 */
export const BIN = "merged.bin";

/** How an image file is written: lossy colour, data channels lossy at a higher quality, or exactly. */
type ImageKind = "colour" | "data" | "exact";

/** Writes RGBA8 `texels`, `width`×`height`, as an image file of `kind`. */
export type EncodeFile = (texels: Uint8Array, width: number, height: number, kind: ImageKind) => Promise<Uint8Array>;
/** Decodes an image file to RGBA8 texels, or to a bitmap of them. */
export type DecodeFile = (file: Uint8Array) => Promise<Uint8Array<ArrayBuffer> | ImageBitmap>;

/** The root's DRAWCALL_merged. */
export interface RootExtension {
  /** What was baked, its maps' light and occlusion as an image file in a buffer view, and its bent directions as a texture. */
  baked: { light: boolean; ao: boolean; maps: { width: number; height: number; view: number; bent: number | null } | null } | null;
  /** The reflection probes, their cubemaps' levels as image files in buffer views, per probe and level. */
  probes: (Omit<Probes, "faces"> & { size: number; skip: number; lods: number; views: number[][] }) | null;
}

/** A material's DRAWCALL_merged: its row's shadow flags, and what its glTF material reads back otherwise. */
export interface MaterialExtension {
  castShadow: boolean;
  receiveShadow: boolean;
  /** The exact values its glTF material reads back otherwise, its maps whole where any differs. */
  values?: Partial<StandardData>;
}

/** A texture's DRAWCALL_merged. */
export interface TextureExtension {
  width: number;
  height: number;
  levels: number;
  opaque: boolean;
}

/** A uv transform as KHR_texture_transform gives it. */
export interface UvTransform {
  offset: [number, number];
  rotation: number;
  scale: [number, number];
}

/** A material's texture. */
export interface TextureInfo {
  index: number;
  extensions?: { KHR_texture_transform: UvTransform };
}

/** A table row as a glTF material. */
export interface GltfMaterial {
  name: string;
  extras?: Record<string, unknown>;
  pbrMetallicRoughness: {
    baseColorFactor: number[];
    metallicFactor: number;
    roughnessFactor: number;
    baseColorTexture?: TextureInfo;
    /** Occlusion, roughness and metalness, which `occlusionTexture` names too. */
    metallicRoughnessTexture?: TextureInfo;
  };
  normalTexture?: TextureInfo & { scale: number };
  occlusionTexture?: TextureInfo & { strength: number };
  emissiveTexture?: TextureInfo;
  emissiveFactor: number[];
  alphaMode?: "MASK" | "BLEND";
  alphaCutoff?: number;
  doubleSided?: true;
  extensions?: {
    KHR_materials_emissive_strength?: { emissiveStrength: number };
    KHR_materials_ior?: { ior: number };
    KHR_materials_specular?: { specularFactor: number; specularColorFactor: number[] };
  };
}

/** A sampler, three's anisotropy in its extras. */
export interface GltfSampler {
  magFilter: number;
  minFilter: number;
  wrapS: number;
  wrapT: number;
  extras?: { anisotropy: number };
}

/** A buffer view's KHR_meshopt_compression: where its compressed bytes lie, and how they decode. */
export interface Meshopt {
  buffer: 0;
  byteOffset: number;
  byteLength: number;
  byteStride: number;
  count: number;
  mode: "ATTRIBUTES" | "TRIANGLES";
  filter?: "OCTAHEDRAL" | "EXPONENTIAL";
}

export interface GltfAccessor {
  bufferView: number;
  byteOffset?: number;
  componentType: number;
  normalized?: true;
  count: number;
  type: "SCALAR" | "VEC2" | "VEC3" | "VEC4";
  min?: number[];
  max?: number[];
}

/** A merged mesh's glTF as `writeMerged` writes it, arrays it has none of left out. */
export interface MergedGltf {
  asset: { version: "2.0"; generator: string };
  extensionsUsed: string[];
  extensionsRequired: string[];
  extensions: { [EXTENSION]: RootExtension };
  scene: 0;
  scenes: { nodes: number[] }[];
  nodes: { mesh: number; translation: number[] }[];
  meshes: {
    primitives: { attributes: Record<string, number>; indices: number; material?: number }[];
    extensions: { [EXTENSION]: BatchMaterial };
  }[];
  materials?: (GltfMaterial & { extensions: NonNullable<GltfMaterial["extensions"]> & { [EXTENSION]: MaterialExtension } })[];
  textures?: { name: string; sampler: number; extensions: { EXT_texture_webp: { source: number }; [EXTENSION]: TextureExtension } }[];
  samplers?: GltfSampler[];
  images?: ({ uri: string; bufferView?: undefined } | { bufferView: number; uri?: undefined; mimeType: "image/webp" })[];
  accessors: GltfAccessor[];
  bufferViews: ({ buffer: number; byteOffset: number; byteLength: number; byteStride?: number; target?: number } & {
    extensions?: { [MESHOPT]: Meshopt };
  })[];
  buffers: [{ uri: string; byteLength: number }, { byteLength: number; extensions: { [MESHOPT]: { fallback: true } } }];
}

/** The meshopt extension geometry is compressed with. */
export const MESHOPT = "KHR_meshopt_compression";

/** Component types by their typed arrays. */
export const COMPONENT = { BYTE: 5120, UNSIGNED_BYTE: 5121, UNSIGNED_SHORT: 5123, UNSIGNED_INT: 5125, FLOAT: 5126 } as const;

/**
 * How a vertex attribute is stored: its accessor type and component, and the meshoptimizer filter it is stored
 * through. The exponential filter keeps `bits` of mantissa, one exponent shared by a vertex's components; the
 * octahedral one keeps `bits` of angle and decodes to a signed byte per component, four per vertex,
 * KHR_mesh_quantization's layout.
 */
export interface Encoding {
  type: GltfAccessor["type"];
  componentType: number;
  normalized?: true;
  filter?: Meshopt["filter"];
  bits?: number;
}

/**
 * A batch's standard attributes by their glTF names and how each is stored: positions an 18-bit mantissa, a quarter of
 * a millimetre 30 m from their node's origin however far that lies from the scene's; uvs 20 bits, a tenth of a texel
 * of a 2048² texture repeated 30 times; normals and tangents 8 bits of octahedral angle, the w of tangents their
 * handedness, as the GPU draws them.
 */
export const ATTRIBUTES: Record<"position" | "normal" | "tangent" | "uv" | "color", Encoding & { name: string }> = {
  position: { name: "POSITION", type: "VEC3", componentType: COMPONENT.FLOAT, filter: "EXPONENTIAL", bits: 18 },
  normal: { name: "NORMAL", type: "VEC3", componentType: COMPONENT.BYTE, normalized: true, filter: "OCTAHEDRAL", bits: 8 },
  tangent: { name: "TANGENT", type: "VEC4", componentType: COMPONENT.BYTE, normalized: true, filter: "OCTAHEDRAL", bits: 8 },
  uv: { name: "TEXCOORD_0", type: "VEC2", componentType: COMPONENT.FLOAT, filter: "EXPONENTIAL", bits: 20 },
  color: { name: "COLOR_0", type: "VEC4", componentType: COMPONENT.UNSIGNED_BYTE, normalized: true },
};

/**
 * The custom attributes of what was baked: each vertex's place in the baked map, normalized, and its baked values,
 * light's three and AO's four (occlusion and bent direction), of those baked, front and back.
 */
export const BAKED = {
  bakedUv: "_BAKED_UV",
  bakedBackUv: "_BAKED_BACK_UV",
  baked: { light: "_BAKED_LIGHT", ao: "_BAKED_AO" },
  bakedBack: { light: "_BAKED_BACK_LIGHT", ao: "_BAKED_BACK_AO" },
} as const;

/** The bits of mantissa baked values keep. */
export const BAKED_BITS = 16;
