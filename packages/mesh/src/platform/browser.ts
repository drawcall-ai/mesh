import { WebGPURenderer } from "three/webgpu";
import type { Platform } from "./platform.ts";

/** Loading in a browser, on its own GPU. */
export const browser: Platform = {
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
  async encodeImage(texels, width, height, lossless) {
    const canvas = new OffscreenCanvas(width, height);
    context(canvas).putImageData(new ImageData(new Uint8ClampedArray(texels), width, height), 0, 0);
    const blob = await canvas.convertToBlob(lossless ? { type: "image/png" } : { type: "image/webp", quality: 0.75 });
    return new Uint8Array(await blob.arrayBuffer());
  },
  // A bitmap of the file's values as they are, without colour management or colour multiplied by alpha, which the GPU
  // takes as it is.
  decodeImage: (file) => createImageBitmap(new Blob([new Uint8Array(file)]), { colorSpaceConversion: "none", premultiplyAlpha: "none" }),
};

function context(canvas: OffscreenCanvas): OffscreenCanvasRenderingContext2D {
  const drawing = canvas.getContext("2d");
  if (!drawing) throw new Error("@drawcall/mesh: this browser gives no 2D canvas for encoding textures");
  return drawing;
}
