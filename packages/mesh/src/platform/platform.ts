import type { WebGPURenderer } from "three/webgpu";
import type { BuiltData } from "@drawcall/merge";
import type { DecodeFile } from "../merged/schema.ts";
import type { WrittenMerged } from "../merged/write.ts";

/** What loading needs from where it runs: its GPU, a renderer to build with, decoding image files, and writing entries. */
export interface Platform {
  /**
   * A new device, which the caller owns and destroys, with the texture compression of the adapter, whose blocks
   * textures are encoded in, on that device.
   */
  device(): Promise<GPUDevice>;
  /** Run `build`, the source included, with a WebGPURenderer of its own. */
  session<T>(build: (renderer: WebGPURenderer) => Promise<T>): Promise<T>;
  /**
   * `merged` as the glTF JSON and the files it names, which its entries store. Only a platform that stores entries,
   * which browsers do not, writes them, so that pages load no writer.
   */
  write?(merged: BuiltData): Promise<WrittenMerged>;
  /** An image file `write` wrote decoded to RGBA8 texels, or to a bitmap of them. */
  decodeFile: DecodeFile;
}

/**
 * The features among `features` a device drawing and encoding blocks requests: texture compression, and half floats,
 * which encode faster.
 */
export const encoding = (features: ReadonlySet<string>): GPUFeatureName[] =>
  (["texture-compression-bc", "texture-compression-astc", "shader-f16"] as const).filter((feature) => features.has(feature));
