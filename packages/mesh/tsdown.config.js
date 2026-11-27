import { defineConfig } from "tsdown";

// The browser and Node builds of the one entry, each bundling the workspace's internal packages with the `#platform`
// import resolved for its platform. Types come from the browser build, which both share; they name WebGPU's types.
export default defineConfig([
  {
    entry: { index: "src/index.ts" },
    platform: "browser",
    dts: { generator: "oxc" },
    banner: { dts: '/// <reference types="@webgpu/types" />' },
  },
  { entry: { node: "src/index.ts" }, platform: "node", fixedExtension: false, dts: false, clean: false },
]);
