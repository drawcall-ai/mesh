import type { BlockFormat } from "../merged.js";

/**
 * The block format a GPU of these features samples. Here rather than beside the formats, whose module the published
 * types reach, as they need no WebGPU types.
 */
export const blockFormatOf = (features: GPUSupportedFeatures): BlockFormat => (features.has("texture-compression-bc") ? "bc7" : "astc");
