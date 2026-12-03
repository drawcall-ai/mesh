import type { Node, Renderer, Texture } from "three/webgpu";
import { ArrayTextures } from "./textures/array.ts";
import { deviceOf } from "./three.ts";
import { ResourceTableTextures, attachTable, tableOf } from "./textures/resource-table.ts";

export interface BindlessOptions {
  /**
   * Textures and samplers a fragment shader keeps for everything else it reads, such as shadow maps and the
   * environment, which texture arrays leave free. Defaults to 4.
   */
  reserve?: number;
}

/** The textures of one renderer, each sampled by a handle. */
export interface BindlessTextures {
  /** Whether handles index a WebGPU resource table, rather than texture arrays. */
  readonly tables: boolean;
  /** GPU memory the registered textures take, including free array layers. */
  readonly byteLength: number;
  /**
   * Copy `texture` into GPU memory of these textures and return its handle. The texture must have loaded, as a 2D image
   * compressed in 4x4 blocks, with the size and mip levels it is sampled at; it may be disposed afterwards.
   */
  register(texture: Texture): number;
  /**
   * Let go of a registered texture, whose handle must not be sampled afterwards: resource tables free its memory, and
   * texture arrays keep its layer for the next texture they hold, and a material's compile frees the free layers after
   * the last one in use. A texture array stays until `dispose`.
   */
  release(handle: number): void;
  /**
   * The texture `handle` names, sampled at `uv` in a fragment shader, with its sampler's wrapping, filtering and
   * anisotropy. With texture arrays, a material compiled before textures of a new format, size, mip levels or sampler
   * were registered samples them once it is compiled again, and building the node trims each array after its last layer
   * in use.
   */
  sample(handle: Node<"uint">, uv: Node<"vec2">): Node<"vec4">;
  /** Let go of every registered texture and free its memory. Registering afterwards starts afresh. */
  dispose(): void;
}

/**
 * A WebGPU device with every feature its adapter has, and the most textures and storage buffers per shader, for
 * `new WebGPURenderer({ device })`: three requests only the features it knows, which resource tables are not yet.
 * Where the adapter has resource tables, the device gets one, which its bindless textures then use, and every pipeline
 * it makes needs: render bundles, which take no table, cannot draw on it, with or without bindless textures.
 */
export async function bindlessDevice(options?: GPURequestAdapterOptions): Promise<GPUDevice> {
  const adapter = await navigator.gpu?.requestAdapter(options);
  if (!adapter) throw new Error("@drawcall/mesh: this browser has no WebGPU adapter");
  // The adapter's features are feature names, which @webgpu/types types as strings.
  const requiredFeatures = [...adapter.features] as GPUFeatureName[];
  // All the textures and samplers the adapter lets a shader bind, which texture arrays spend one each of, and all its
  // storage buffers, of which a resource table takes one in every pipeline: a pipeline binding the default 8 of its own
  // needs 9. The vertex and fragment stages' own limits follow, as the adapter's features include
  // core-features-and-limits.
  const { maxSampledTexturesPerShaderStage, maxSamplersPerShaderStage, maxStorageBuffersPerShaderStage } = adapter.limits;
  const device = await adapter.requestDevice({
    requiredFeatures,
    requiredLimits: { maxSampledTexturesPerShaderStage, maxSamplersPerShaderStage, maxStorageBuffersPerShaderStage },
  });
  attachTable(device);
  return device;
}

const perDevice = new WeakMap<GPUDevice, { renderer: Renderer; textures: BindlessTextures; reserve: number }>();

/**
 * The bindless textures of `renderer`, a WebGPURenderer initialised on WebGPU; made at the first call, which `options`
 * configure: in the resource table of a device from `bindlessDevice` where it has one, else in texture arrays. A device
 * has them for one renderer, since a pass binds one resource table.
 */
export function bindless(renderer: Renderer, { reserve }: BindlessOptions = {}): BindlessTextures {
  const device = deviceOf(renderer);
  const { maxSampledTexturesPerShaderStage, maxSamplersPerShaderStage } = device.limits;
  const limit = Math.min(maxSampledTexturesPerShaderStage, maxSamplersPerShaderStage);
  // Checked on a device with a resource table too, which reserves nothing, so that a page that runs with tables also
  // runs without.
  if (reserve !== undefined && !(Number.isInteger(reserve) && reserve >= 0 && reserve < limit))
    throw new Error(`@drawcall/mesh: reserve ${reserve} must be a whole number below the ${limit} textures and samplers a shader may sample`);
  const existing = perDevice.get(device);
  if (existing) {
    if (existing.renderer !== renderer) throw new Error("@drawcall/mesh: this device's bindless textures belong to another renderer");
    if (reserve !== undefined && reserve !== existing.reserve)
      throw new Error(`@drawcall/mesh: this renderer's textures were made with reserve ${existing.reserve}, not ${reserve}`);
    return existing.textures;
  }
  const table = tableOf(device);
  const made = reserve ?? 4;
  const textures = table ? new ResourceTableTextures(renderer, table) : new ArrayTextures(renderer, limit - made);
  perDevice.set(device, { renderer, textures, reserve: made });
  return textures;
}
