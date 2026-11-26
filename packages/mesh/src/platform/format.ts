import type { BlockFormat } from "../merged.js";

/** The block format a GPU of these features samples: every WebGPU adapter samples BC7 or else ASTC 4x4. */
export const blockFormatOf = (features: GPUSupportedFeatures): BlockFormat => (features.has("texture-compression-bc") ? "bc7" : "astc");
