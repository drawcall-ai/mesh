import type { Node, Renderer, Texture } from "three/webgpu";
import { ArrayTextures } from "./textures/array.js";
import { deviceOf } from "./three.js";
import { TableTextures, hasTables } from "./textures/table.js";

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
   * with every mip level its sampler reads, and keep a compressed one's size and levels.
   */
  register(texture: Texture): number;
  /**
   * Let go of a registered texture, whose handle must not be sampled afterwards: resource tables free its memory, and
   * texture arrays keep its layer for the next texture they hold, or free it with the layers above it when a material
   * compiles. A texture array stays until `dispose`.
   */
  release(handle: number): void;
  /**
   * The texture `handle` names, sampled at `uv` in a fragment shader, with its sampler's wrapping, filtering and
   * anisotropy. A material compiled before textures of a new format, size or sampler were registered samples them once
   * it is compiled again. Building the node compacts texture arrays to the layers in use.
   */
  sample(handle: Node<"uint">, uv: Node<"vec2">): Node<"vec4">;
  /** Let go of every registered texture and free its memory. Registering afterwards starts afresh. */
  dispose(): void;
}

/**
 * A WebGPU device with every feature its adapter has, and the most textures per shader, for
 * `new WebGPURenderer({ device })`: three requests only the features it knows, which resource tables are not yet.
 */
export async function bindlessDevice(options?: GPURequestAdapterOptions): Promise<GPUDevice> {
  const adapter = await navigator.gpu?.requestAdapter(options);
  if (!adapter) throw new Error("@drawcall/bindless: this browser has no WebGPU adapter");
  // The adapter's features are feature names, which @webgpu/types types as strings.
  const requiredFeatures = [...adapter.features] as GPUFeatureName[];
  // All the textures and samplers the adapter lets a shader bind, which texture arrays spend one each of.
  const { maxSampledTexturesPerShaderStage, maxSamplersPerShaderStage } = adapter.limits;
  return adapter.requestDevice({ requiredFeatures, requiredLimits: { maxSampledTexturesPerShaderStage, maxSamplersPerShaderStage } });
}

const perDevice = new WeakMap<GPUDevice, { renderer: Renderer; textures: BindlessTextures; options: Required<BindlessOptions> }>();

/**
 * The bindless textures of `renderer`, a WebGPURenderer initialised on WebGPU; made at the first call, which `options`
 * configure. A device has them for one renderer, since a pass binds one resource table.
 */
export function bindless(renderer: Renderer, options: BindlessOptions = {}): BindlessTextures {
  const wanted = { reserve: options.reserve ?? 4, tables: options.tables ?? true };
  const device = deviceOf(renderer);
  const existing = perDevice.get(device);
  if (existing) {
    if (existing.renderer !== renderer) throw new Error("@drawcall/bindless: this device's bindless textures belong to another renderer");
    const differ =
      (options.reserve ?? existing.options.reserve) !== existing.options.reserve || (options.tables ?? existing.options.tables) !== existing.options.tables;
    if (differ)
      throw new Error(`@drawcall/bindless: this renderer's textures were made with ${JSON.stringify(existing.options)}, not ${JSON.stringify(options)}`);
    return existing.textures;
  }
  const tables = wanted.tables && hasTables(renderer);
  // Passes three began before take no table, which the pipelines it compiles from now on need.
  if (tables && Reflect.get(renderer, "_currentRenderContext") !== null)
    throw new Error(
      "@drawcall/bindless: call bindless(renderer) outside a render, before any material that samples it compiles, since the passes of a render under way take no resource table",
    );
  const { maxSampledTexturesPerShaderStage, maxSamplersPerShaderStage } = device.limits;
  const textures = tables
    ? new TableTextures(renderer)
    : new ArrayTextures(renderer, Math.min(maxSampledTexturesPerShaderStage, maxSamplersPerShaderStage) - wanted.reserve);
  perDevice.set(device, { renderer, textures, options: { ...wanted, tables: textures.tables } });
  return textures;
}
