import { WebGPURenderer } from "three/webgpu";
import { writeMerged } from "../merged/write.ts";
import type { EncodeFile } from "../merged/schema.ts";
import { bufferLimits, encoding, type Platform } from "./platform.ts";

let sessions: Promise<unknown> = Promise.resolve();

/**
 * Optional peer dependency `name`, imported by `load` when a load first merges or reads in Node, so that Node code that
 * only imports this package, such as a server's, needs none of them.
 */
async function peer<T>(name: string, load: () => Promise<T>): Promise<T> {
  try {
    return await load();
  } catch (error) {
    // Node's own words for the package itself missing, rather than one it imports.
    const missing = error instanceof Error && "code" in error && error.code === "ERR_MODULE_NOT_FOUND" && error.message.includes(`'${name}'`);
    if (!missing) throw error;
    throw new Error(`@drawcall/mesh: loading in Node needs ${name}; install it`, { cause: error });
  }
}
const webgpu = () => peer("@drawcall/webgpu", () => import("@drawcall/webgpu"));
async function requestAdapter(): Promise<GPUAdapter> {
  const adapter = await (await webgpu()).requestAdapter();
  if (!adapter) throw new Error("@drawcall/mesh: @drawcall/webgpu found no adapter");
  return adapter;
}
const sharp = async () => (await peer("sharp", () => import("sharp"))).default;

/**
 * Loading in Node, as the cache plugin runs it: on @drawcall/webgpu's adapter, the GPU or its CPU renderer, with the
 * browser globals and image decoding it installs for three's loaders by the time a session's canvas exists, and sharp
 * for texture files. Builds take turns: in parallel they finish about as soon and hold more of the GPU's memory at once.
 */
export const node: Platform = {
  async device() {
    const adapter = await requestAdapter();
    return adapter.requestDevice({ requiredFeatures: encoding(adapter.features) });
  },
  session(build) {
    const run = sessions.then(async () => {
      const requiredLimits = bufferLimits(await requestAdapter());
      const canvas = await (await webgpu()).createCanvas(1, 1);
      // @types/three types the canvas as the DOM's, which the Node canvas implements as far as the renderer uses it.
      const renderer = new WebGPURenderer({ canvas: canvas as unknown as HTMLCanvasElement, requiredLimits });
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
  write: (merged) => writeMerged(merged, encodeFile),
  // RGBA8 texels off sharp's pooled buffer, which may be shared.
  async decodeFile(file) {
    const { data, info } = await (await sharp())(file).toColourspace("srgb").ensureAlpha().raw().toBuffer({ resolveWithObject: true });
    if (info.channels !== 4) throw new Error(`@drawcall/mesh: a texture file decoded to ${info.channels} channels, not 4`);
    return Uint8Array.from(data);
  },
};

// Lossy WebP at quality 90, below which the file, rather than the page's block compression, loses most of a texture's
// detail. It subsamples colour differences, which data channels, varying apart from each other, are full of: the
// sharper conversion to YUV keeps them.
const encodeFile: EncodeFile = async (texels, width, height, kind) => {
  const image = (await sharp())(texels, { raw: { width, height, channels: 4 } });
  const file = kind === "exact" ? image.webp({ lossless: true, effort: 4 }) : image.webp({ quality: 90, alphaQuality: 100, smartSubsample: true, effort: 4 });
  return new Uint8Array(await file.toBuffer());
};
