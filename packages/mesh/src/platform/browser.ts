import { WebGPURenderer } from "three/webgpu";
import type { BlockFormat } from "../merged.js";

// What loading needs from the browser: the block format its GPU samples, and a renderer to build with on a miss.

/** The formats a load stores: the one this page draws, since a browser builds only for itself. */
export const storedFormats = async (): Promise<BlockFormat[]> => [await drawnFormat()];

let drawn: Promise<BlockFormat> | undefined;

/**
 * The block format the default adapter samples, which every WebGPURenderer on it does: three requests every
 * texture-compression feature the adapter has.
 */
export function drawnFormat(): Promise<BlockFormat> {
  drawn ??= (async () => {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error("@drawcall/mesh: this browser has no WebGPU adapter");
    return adapter.features.has("texture-compression-bc") ? "bc7" : "astc";
  })();
  return drawn;
}

/** Run `build` with a WebGPURenderer of its own. */
export async function session<T>(build: (renderer: WebGPURenderer) => Promise<T>): Promise<T> {
  const renderer = new WebGPURenderer();
  try {
    await renderer.init();
    return await build(renderer);
  } finally {
    renderer.dispose();
  }
}
