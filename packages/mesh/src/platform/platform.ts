import type { WebGPURenderer } from "three/webgpu";
import type { ImageKind, SourceFile } from "../codec.ts";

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
  /**
   * An image file `encodeFile` wrote, or that the source loaded, decoded to RGBA8 texels, a grey one's in every colour
   * channel, or to a bitmap of them; upside down if `flipped`.
   */
  decodeFile(file: Uint8Array, flipped: boolean): Promise<Uint8Array<ArrayBuffer> | ImageBitmap>;
  /**
   * The image file at `url` that the source loaded, with its texels, on a platform that stores entries, which keeps
   * such files as they are.
   */
  sourceFile?(url: string): Promise<SourceFile>;
}

/** The texture-compression features among `features`, which a device for drawing and encoding blocks needs. */
export const compression = (features: ReadonlySet<string>): GPUFeatureName[] =>
  (["texture-compression-bc", "texture-compression-astc"] as const).filter((feature) => features.has(feature));
