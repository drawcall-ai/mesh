import { defineConfig } from "vitest/config";

// The built package as the cache plugin runs it in Node, merging and baking AO on a WebGPU device of @drawcall/webgpu.
export default defineConfig({ test: { include: ["test/**/*.test.ts"], testTimeout: 300_000 } });
