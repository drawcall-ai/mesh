import type { Node, Renderer, Texture } from "three/webgpu";
import { Arrays } from "./arrays.js";
import { deviceOf } from "./gpu.js";
import type { Storage } from "./storage.js";
import { Table, tableExtension } from "./table.js";

export interface BindlessOptions {
  /**
   * Sampled textures a fragment shader keeps for everything else it reads, such as shadow maps and the environment,
   * which texture arrays leave free. Defaults to 4.
   */
  reserve?: number;
  /** Whether to use WebGPU resource tables where the device has them. Defaults to true; false always uses texture arrays. */
  tables?: boolean;
}

/** The textures of one renderer, each sampled by a handle. */
export interface BindlessTextures {
  /** Whether handles index a WebGPU resource table, rather than texture arrays. */
  readonly tables: boolean;
  /** GPU memory the registered textures take, including free array layers. */
  readonly byteLength: number;
  /**
   * Copy `texture` into GPU memory of these textures and return its handle. The texture must have loaded; it may be
   * disposed afterwards. Texture arrays stretch an uncompressed texture to the smallest power-of-two square that holds it,
   * with every mip level, and keep a compressed one's size and levels.
   */
  register(texture: Texture): number;
  /** Free the memory of a registered texture. Its handle must not be sampled afterwards. */
  release(handle: number): void;
  /**
   * The texture `handle` names, sampled at `uv` in a fragment shader, with its sampler's wrapping, filtering and
   * anisotropy. A material compiled before textures of a new format, size or sampler were registered samples them once
   * it is compiled again.
   */
  sample(handle: Node<"uint">, uv: Node<"vec2">): Node<"vec4">;
  /** Free every registered texture, after which `bindless` makes the renderer new ones. */
  dispose(): void;
}

/**
 * A WebGPU device with every feature its adapter has, for `new WebGPURenderer({ device })`: three requests only the
 * features it knows, which resource tables are not yet.
 */
export async function bindlessDevice(options?: GPURequestAdapterOptions): Promise<GPUDevice> {
  const adapter = await navigator.gpu?.requestAdapter(options);
  if (!adapter) throw new Error("@drawcall/bindless: this browser has no WebGPU adapter");
  return adapter.requestDevice({ requiredFeatures: [...adapter.features] as GPUFeatureName[] });
}

const made = new WeakMap<GPUDevice, { storage: Storage; options: Required<BindlessOptions> }>();

/**
 * The bindless textures of `renderer`, a WebGPURenderer initialised on WebGPU; made at the first call, which `options`
 * configure. Renderers on one device share them, since a pass binds one resource table.
 */
export function bindless(renderer: Renderer, options: BindlessOptions = {}): BindlessTextures {
  const wanted = { reserve: options.reserve ?? 4, tables: options.tables ?? true };
  const device = deviceOf(renderer);
  const existing = made.get(device);
  if (existing) {
    if (Object.keys(options).length && JSON.stringify(existing.options) !== JSON.stringify(wanted))
      throw new Error(`@drawcall/bindless: this renderer's textures were made with ${JSON.stringify(existing.options)}, not ${JSON.stringify(wanted)}`);
    return existing.storage;
  }
  const extension = wanted.tables ? tableExtension(renderer) : undefined;
  const { maxSampledTexturesPerShaderStage, maxSamplersPerShaderStage } = device.limits;
  const storage = extension
    ? new Table(renderer, extension)
    : new Arrays(renderer, Math.min(maxSampledTexturesPerShaderStage, maxSamplersPerShaderStage) - wanted.reserve);
  const dispose = storage.dispose.bind(storage);
  storage.dispose = () => {
    dispose();
    made.delete(device);
  };
  made.set(device, { storage, options: wanted });
  return storage;
}
