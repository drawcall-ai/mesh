import { WebGPURenderer } from "three/webgpu";
import { compression, type Platform } from "./platform.ts";

/** Loading in a browser, on its own GPU. */
export const browser: Platform = {
  // On the default adapter, which every WebGPURenderer on it samples the block formats of: three requests every
  // texture-compression feature the adapter has. A renderer on a device of its own needs the same compression feature.
  async device() {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error("@drawcall/mesh: this browser has no WebGPU adapter");
    return adapter.requestDevice({ requiredFeatures: compression(adapter.features) });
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
  // Browsers write WebP at the qualities Node does, without its sharper conversion of data to YUV.
  async encodeFile(texels, width, height, kind) {
    const canvas = new OffscreenCanvas(width, height);
    context(canvas).putImageData(new ImageData(new Uint8ClampedArray(texels), width, height), 0, 0);
    const blob = await canvas.convertToBlob({ type: "image/webp", quality: kind === "colour" ? 0.75 : kind === "data" ? 0.9 : 0.76 });
    return new Uint8Array(await blob.arrayBuffer());
  },
  // A bitmap of the file's values as they are, without colour management or colour multiplied by alpha, which the GPU
  // takes as it is.
  decodeFile: (file, flipped) =>
    createImageBitmap(new Blob([new Uint8Array(file)]), {
      colorSpaceConversion: "none",
      premultiplyAlpha: "none",
      imageOrientation: flipped ? "flipY" : "from-image",
    }),
  // A page that merges for itself encodes every texture: comparing its source files texel by texel would take long.
  sourceFile: async () => null,
};

function context(canvas: OffscreenCanvas): OffscreenCanvasRenderingContext2D {
  const drawing = canvas.getContext("2d");
  if (!drawing) throw new Error("@drawcall/mesh: this browser gives no 2D canvas for encoding textures");
  return drawing;
}
