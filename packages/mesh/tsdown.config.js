import { defineConfig } from "tsdown";

// One build of the browser and Node entries, which share every chunk but the platform each loads with, and bundle the
// workspace's internal packages. Types come from the browser entry, which the Node one exports too; they name WebGPU's.
export default defineConfig({
  entry: { index: "src/index.ts", node: "src/node.ts" },
  platform: "neutral",
  dts: { generator: "oxc", entry: ["src/index.ts"] },
  banner: { dts: '/// <reference types="@webgpu/types" />' },
});
