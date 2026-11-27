import type { WebGPURenderer } from "three/webgpu";
import type { ImageKind } from "../codec.ts";

/** What loading needs from where it runs: its GPU, a renderer to build with, and image files for textures. */
export interface Platform {
  /** A device with the texture compression of the adapter, whose blocks textures are encoded in, on that device. */
  device(): Promise<GPUDevice>;
  /** Run `build`, the source included, with a WebGPURenderer of its own. */
  session<T>(build: (renderer: WebGPURenderer) => Promise<T>): Promise<T>;
  /**
   * RGBA8 `texels`, `width`×`height`, as an image file of `kind`; a grey file keeps the first channel alone. Only a
   * platform that stores entries, which browsers do not, encodes them.
   */
  encodeFile?(texels: Uint8Array, width: number, height: number, kind: ImageKind): Promise<Uint8Array>;
  /** An image file `encodeFile` wrote decoded to RGBA8 texels, a grey one's in every colour channel, or to a bitmap of them. */
  decodeFile(file: Uint8Array): Promise<Uint8Array<ArrayBuffer> | ImageBitmap>;
}

/** The texture-compression features among `features`, which a device for drawing and encoding blocks needs. */
export const compression = (features: ReadonlySet<string>): GPUFeatureName[] =>
  (["texture-compression-bc", "texture-compression-astc"] as const).filter((feature) => features.has(feature));

/** The features among `features` a device encoding blocks requests: compression, and half floats, which encode faster. */
export const encoding = (features: ReadonlySet<string>): GPUFeatureName[] => [
  ...compression(features),
  ...(features.has("shader-f16") ? (["shader-f16"] as const) : []),
];
