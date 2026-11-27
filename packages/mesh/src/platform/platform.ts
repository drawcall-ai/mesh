import type { WebGPURenderer } from "three/webgpu";

/** What loading needs from where it runs: its GPU, a renderer to build with, and image files for textures. */
export interface Platform {
  /** The adapter whose texture compression decides the block format drawn. */
  adapter(): Promise<GPUAdapter>;
  /** Run `build`, the source included, with a WebGPURenderer of its own. */
  session<T>(build: (renderer: WebGPURenderer) => Promise<T>): Promise<T>;
  /**
   * RGBA8 `texels`, `width`×`height`, as an image file: WebP of high quality, or a lossless file for `lossless`, which
   * keeps only the first channel where it can.
   */
  encodeImage(texels: Uint8Array, width: number, height: number, lossless: boolean): Promise<Uint8Array>;
  /** An image file `encodeImage` wrote, decoded to its RGBA8 texels as it wrote them, or to a bitmap of them. */
  decodeImage(file: Uint8Array): Promise<Uint8Array | ImageBitmap>;
}
