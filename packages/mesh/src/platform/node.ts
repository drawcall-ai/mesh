import { createCanvas, requestAdapter } from "@drawcall/webgpu";
import { WebGPURenderer } from "three/webgpu";
import type { Platform } from "./platform.ts";

let sessions: Promise<unknown> = Promise.resolve();

/**
 * Loading in Node, as the cache plugin runs it: every block format, for every page, on @drawcall/webgpu's adapter, the
 * GPU or its CPU renderer, whose canvas also gives three's loaders the image decoding and globals of a browser. Builds
 * take turns: a canvas installs those globals for the process.
 */
export const node: Platform = {
  storesEveryFormat: true,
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
};
