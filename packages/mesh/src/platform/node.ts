import { createCanvas, requestAdapter } from "@drawcall/webgpu";
import { WebGPURenderer } from "three/webgpu";

// What loading needs in Node, as the cache plugin runs it: a GPU and a renderer on @drawcall/webgpu, which also gives
// three's loaders the image decoding and globals of a browser.

/** Whether a load stores every block format: Node stores them all, for pages to pick from. */
export const storesEveryFormat = true;

/** @drawcall/webgpu's adapter: the GPU, or its CPU renderer. */
export async function adapter(): Promise<GPUAdapter> {
  const found = await requestAdapter();
  if (!found) throw new Error("@drawcall/mesh: @drawcall/webgpu found no adapter");
  return found;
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
