import type { WebGPURenderer } from "three/webgpu";

/** What loading needs from where it runs: its GPU, a renderer to build with on a miss, and which formats to store. */
export interface Platform {
  /** Whether a load stores every block format, for pages to pick from, or only the one its GPU samples. */
  storesEveryFormat: boolean;
  /** The adapter whose texture compression decides the block format drawn. */
  adapter(): Promise<GPUAdapter>;
  /** Run `build`, the source included, with a WebGPURenderer of its own. */
  session<T>(build: (renderer: WebGPURenderer) => Promise<T>): Promise<T>;
}
