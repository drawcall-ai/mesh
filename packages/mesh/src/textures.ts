import { bindless, type BindlessOptions } from "@drawcall/bindless";
import type { Renderer } from "three/webgpu";

/** The textures merged meshes register with a renderer, sampled by handle. */
export interface MeshTextures {
  /** Whether they sit in a WebGPU resource table, rather than texture arrays. */
  readonly tables: boolean;
  /** The GPU memory they take, including free array layers. */
  readonly byteLength: number;
}

/**
 * The textures merged meshes register with `renderer`, a WebGPURenderer initialised on WebGPU; `options` configure
 * them, which only the first call, before a merged material first compiles, may do.
 */
export function meshTextures(renderer: Renderer, options?: BindlessOptions): MeshTextures {
  return bindless(renderer, options);
}
