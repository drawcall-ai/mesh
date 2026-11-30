import { playwright } from "@vitest/browser-playwright";
import { defineConfig } from "vitest/config";

// The internal packages' tests run in the browser: WebGPU in the headless shell, on the local GPU, or on SwiftShader,
// Chromium's CPU adapter, in CI. The unsafe flag exposes the experimental resource tables.
export default defineConfig({
  test: {
    include: ["test/**/*.test.ts"],
    testTimeout: 300_000,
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
});
