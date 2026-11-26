import { createCanvas, requestAdapter } from "@drawcall/webgpu";
import { WebGPURenderer } from "three/webgpu";
import { BLOCK_FORMATS, type BlockFormat } from "../merged.js";
import { blockFormatOf } from "./format.js";

// What loading needs in Node, as the cache plugin runs it: every block format, for every page, and a renderer on
// @drawcall/webgpu, which also gives three's loaders the image decoding and globals of a browser.

/** The formats a load stores: all of them, which pages pick from. */
export const storedFormats = async (): Promise<BlockFormat[]> => [...BLOCK_FORMATS];

let drawn: Promise<BlockFormat> | undefined;

/** The block format @drawcall/webgpu's adapter, the GPU or its CPU renderer, samples. */
export function drawnFormat(): Promise<BlockFormat> {
  drawn ??= (async () => {
    const adapter = await requestAdapter();
    if (!adapter) throw new Error("@drawcall/mesh: @drawcall/webgpu found no adapter");
    return blockFormatOf(adapter.features);
  })();
  return drawn;
}

let sessions: Promise<unknown> = Promise.resolve();

/**
 * Run `build`, the source included, with a WebGPURenderer on a canvas of @drawcall/webgpu. Builds take turns: a canvas
 * installs the browser globals three's loaders use for the process.
 */
export function session<T>(build: (renderer: WebGPURenderer) => Promise<T>): Promise<T> {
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
}
