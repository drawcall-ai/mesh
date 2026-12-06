import { WebGPURenderer } from "three/webgpu";
import { bufferLimits, encoding, type Platform } from "./platform.ts";

async function requestAdapter(): Promise<GPUAdapter> {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error("@drawcall/mesh: this browser has no WebGPU adapter");
  return adapter;
}

/** Loading in a browser, on its own GPU. */
export const browser: Platform = {
  // On the default adapter, which every WebGPURenderer on it samples the block formats of: three requests every
  // texture-compression feature the adapter has. A renderer on a device of its own needs the same compression feature.
  async device() {
    const adapter = await requestAdapter();
    return adapter.requestDevice({ requiredFeatures: encoding(adapter.features) });
  },
  async session(build) {
    const renderer = new WebGPURenderer({ requiredLimits: bufferLimits(await requestAdapter()) });
    try {
      await renderer.init();
      return await build(renderer);
    } finally {
      await renderer.dispose();
    }
  },
  // A bitmap of the file's values as they are, without colour management or colour multiplied by alpha, which the GPU
  // takes as it is.
  decodeFile: (file) => createImageBitmap(new Blob([new Uint8Array(file)]), { colorSpaceConversion: "none", premultiplyAlpha: "none" }),
};
