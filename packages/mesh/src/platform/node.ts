import { createCanvas, requestAdapter } from "@drawcall/webgpu";
import sharp from "sharp";
import { WebGPURenderer } from "three/webgpu";
import { compression, type Platform } from "./platform.ts";

let sessions: Promise<unknown> = Promise.resolve();

/**
 * Loading in Node, as the cache plugin runs it: on @drawcall/webgpu's adapter, the GPU or its CPU renderer, whose
 * canvas also gives three's loaders the image decoding and globals of a browser, with sharp for texture files. Builds
 * take turns: a canvas installs those globals for the process.
 */
export const node: Platform = {
  async device() {
    const adapter = await requestAdapter();
    if (!adapter) throw new Error("@drawcall/mesh: @drawcall/webgpu found no adapter");
    return adapter.requestDevice({ requiredFeatures: compression(adapter.features) });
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
  // Lossy WebP subsamples colour differences, which data channels, varying apart from each other, are full of: data
  // repacked from several sources gets its sharper conversion to YUV and a high quality, and the grey AO map keeps its
  // one channel alone.
  async encodeFile(texels, width, height, kind) {
    const image = sharp(texels, { raw: { width, height, channels: 4 } });
    const file =
      kind === "grey"
        ? image.extractChannel(0).webp({ quality: 76, effort: 4 })
        : image.webp(kind === "colour" ? { quality: 75, alphaQuality: 100, effort: 4 } : { quality: 90, alphaQuality: 100, smartSubsample: true, effort: 4 });
    return new Uint8Array(await file.toBuffer());
  },
  async decodeFile(file, flipped) {
    return (await texels(file, flipped)).texels;
  },
  async sourceFile(url) {
    const bytes = new Uint8Array(await (await fetch(url)).arrayBuffer());
    return { bytes, ...(await texels(bytes, false)) };
  },
};

/** `file` decoded to RGBA8 texels, upside down if `flipped`, with its size. */
async function texels(file: Uint8Array, flipped: boolean): Promise<{ texels: Uint8Array<ArrayBuffer>; width: number; height: number }> {
  let image = sharp(file).toColourspace("srgb").ensureAlpha();
  if (flipped) image = image.flip();
  const { data, info } = await image.raw().toBuffer({ resolveWithObject: true });
  if (info.channels !== 4) throw new Error(`@drawcall/mesh: a texture file decoded to ${info.channels} channels, not 4`);
  // Off sharp's pooled buffer, which may be shared.
  return { texels: Uint8Array.from(data), width: info.width, height: info.height };
}
