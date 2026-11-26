import { playwright } from "@vitest/browser-playwright";
import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    projects: [
      // CachedMergedMeshLoader as the cache plugin runs it, on a WebGPU device of @drawcall/webgpu.
      { test: { name: "node", include: ["test/node/**/*.test.ts"], environment: "node", testTimeout: 120_000 } },
      // Merged scenes drawn beside their sources, built in the browser as a page that misses builds them. WebGPU in the
      // headless shell, on the local GPU, or on SwiftShader, Chromium's CPU adapter, in CI.
      {
        test: {
          name: "browser",
          include: ["test/browser/**/*.test.ts"],
          testTimeout: 120_000,
          browser: {
            enabled: true,
            headless: true,
            provider: playwright({
              launchOptions: {
                args: [
                  "--enable-unsafe-webgpu",
                  "--enable-features=Vulkan",
                  "--use-angle=vulkan",
                  "--ignore-gpu-blocklist",
                  ...(process.env.CI ? ["--use-webgpu-adapter=swiftshader"] : []),
                ],
              },
            }),
            instances: [{ browser: "chromium" }],
          },
        },
      },
    ],
  },
});
