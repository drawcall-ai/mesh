import { WebGPURenderer } from "three/webgpu";

// What loading needs from the browser: its GPU, and a renderer to build with on a miss.

/** Whether a load stores every block format: a browser builds only for itself, in the one its GPU samples. */
export const storesEveryFormat = false;

/**
 * The default adapter, which every WebGPURenderer on it samples the block formats of: three requests every
 * texture-compression feature the adapter has. A renderer on a device of its own needs the same compression feature.
 */
export async function adapter(): Promise<GPUAdapter> {
  const found = await navigator.gpu?.requestAdapter();
  if (!found) throw new Error("@drawcall/mesh: this browser has no WebGPU adapter");
  return found;
}

/** Run `build` with a WebGPURenderer of its own. */
export async function session<T>(build: (renderer: WebGPURenderer) => Promise<T>): Promise<T> {
  const renderer = new WebGPURenderer();
  try {
    await renderer.init();
    return await build(renderer);
  } finally {
    await renderer.dispose();
  }
}
