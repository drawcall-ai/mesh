import { WebGPURenderer } from "three/webgpu";
import type { Platform } from "./platform.ts";

/** Loading in a browser, which builds only for itself, in the block format its GPU samples. */
export const browser: Platform = {
  storesEveryFormat: false,
  // The default adapter, which every WebGPURenderer on it samples the block formats of: three requests every
  // texture-compression feature the adapter has. A renderer on a device of its own needs the same compression feature.
  async adapter() {
    const found = await navigator.gpu?.requestAdapter();
    if (!found) throw new Error("@drawcall/mesh: this browser has no WebGPU adapter");
    return found;
  },
  async session(build) {
    const renderer = new WebGPURenderer();
    try {
      await renderer.init();
      return await build(renderer);
    } finally {
      await renderer.dispose();
    }
  },
};
