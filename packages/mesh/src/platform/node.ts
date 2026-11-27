import { createCanvas, requestAdapter } from "@drawcall/webgpu";
import sharp from "sharp";
import { WebGPURenderer } from "three/webgpu";
import type { Platform } from "./platform.ts";

let sessions: Promise<unknown> = Promise.resolve();

/**
 * Loading in Node, as the cache plugin runs it: on @drawcall/webgpu's adapter, the GPU or its CPU renderer, whose canvas
 * also gives three's loaders the image decoding and globals of a browser, with sharp for texture files. Builds take
 * turns: a canvas installs those globals for the process.
 */
export const node: Platform = {
  async adapter() {
    const found = await requestAdapter();
    if (!found) throw new Error("@drawcall/mesh: @drawcall/webgpu found no adapter");
    return found;
  },
  session(build) {
    const run = sessions.then(async () => {
      const canvas = await createCanvas(1, 1);
      const renderer = new WebGPURenderer({ canvas });
      try {
        await renderer.init();
        return await build(renderer);
      } finally {
        await renderer.dispose();
        await canvas.dispose();
      }
    });
    sessions = run.catch(() => {});
    return run;
  },
  async encodeImage(texels, width, height, lossless) {
    const image = sharp(texels, { raw: { width, height, channels: 4 } });
    const file = lossless ? image.extractChannel(0).webp({ lossless: true, effort: 4 }) : image.webp({ quality: 75, alphaQuality: 100, effort: 4 });
    return new Uint8Array(await file.toBuffer());
  },
  async decodeImage(file) {
    const { data, info } = await sharp(file).toColourspace("srgb").ensureAlpha().raw().toBuffer({ resolveWithObject: true });
    if (info.channels !== 4) throw new Error(`@drawcall/mesh: a stored texture decoded to ${info.channels} channels, not 4`);
    return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  },
};
