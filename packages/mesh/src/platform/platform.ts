import type { Object3D } from "three/webgpu";
import type { Baking } from "@drawcall/bake/options";
import type { BlockEncoder } from "../blocks.ts";
import type { DecodeFile } from "../merged/schema.ts";

export interface Platform {
  device(): Promise<GPUDevice>;
  resolve(source: () => Object3D | Promise<Object3D>): Promise<Object3D>;
  /** Merges and bakes `object` into the GLB `writeMerged` writes. */
  compute(object: Object3D, baking: Baking, encoder: Promise<BlockEncoder>): Promise<Uint8Array>;
  decodeFile: DecodeFile;
}

/**
 * The features among `features` a device drawing and encoding blocks requests: texture compression, and half floats,
 * which encode faster.
 */
export const encoding = (features: ReadonlySet<string>): GPUFeatureName[] =>
  (["texture-compression-bc", "texture-compression-astc", "shader-f16"] as const).filter((feature) => features.has(feature));

/**
 * The limits a session's device requests: the largest buffers `adapter` has, rather than WebGPU's default ones, since a
 * bake holds its whole scene in a few.
 */
export const bufferLimits = ({ limits }: GPUAdapter): Record<"maxBufferSize" | "maxStorageBufferBindingSize", number> => ({
  maxBufferSize: limits.maxBufferSize,
  maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize,
});
