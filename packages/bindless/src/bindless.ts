import type { Node, Renderer, Texture } from "three/webgpu";
import { ArrayTextures } from "./textures/array.js";
import { deviceOf } from "./three.js";
import { ResourceTableTextures, attachTable, tableOf } from "./textures/resource-table.js";

export interface BindlessOptions {
  /**
   * Textures and samplers a fragment shader keeps for everything else it reads, such as shadow maps and the
   * environment, which texture arrays leave free. Defaults to 4.
   */
  reserve?: number;
  /**
   * Whether to use the resource table of a device from `bindlessDevice`, where it has one. Defaults to true; false
   * always uses texture arrays.
   */
  tables?: boolean;
}

/** The textures of one renderer, each sampled by a handle. */
export interface BindlessTextures {
  /** Whether handles index a WebGPU resource table, rather than texture arrays. */
  readonly tables: boolean;
  /** GPU memory the registered textures take, including free array layers. */
  readonly byteLength: number;
  /**
   * Copy `texture` into GPU memory of these textures and return its handle. The texture must have loaded, as a 2D image
   * of filterable 8-bit or 16-bit float colour, or compressed in 4x4 blocks; it may be disposed afterwards. Texture
   * arrays stretch an uncompressed texture to the smallest power-of-two square that holds it. Where three gives it mip
   * levels, the layer has every level: its own where it is already that square with a full chain, otherwise averaged
   * from its first; else only its first. They keep a compressed one's size and levels.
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
 * A WebGPU device with every feature its adapter has, and the most textures per shader, for
 * `new WebGPURenderer({ device })`: three requests only the features it knows, which resource tables are not yet.
 * Where the adapter has resource tables, the device gets one, which its bindless textures then use, and every pipeline
 * it makes needs: render bundles, which take no table, cannot draw on it, with or without bindless textures.
 */
export async function bindlessDevice(options?: GPURequestAdapterOptions): Promise<GPUDevice> {
  const adapter = await navigator.gpu?.requestAdapter(options);
  if (!adapter) throw new Error("@drawcall/bindless: this browser has no WebGPU adapter");
  // The adapter's features are feature names, which @webgpu/types types as strings.
  const requiredFeatures = [...adapter.features] as GPUFeatureName[];
  // All the textures and samplers the adapter lets a shader bind, which texture arrays spend one each of.
  const { maxSampledTexturesPerShaderStage, maxSamplersPerShaderStage } = adapter.limits;
  const device = await adapter.requestDevice({ requiredFeatures, requiredLimits: { maxSampledTexturesPerShaderStage, maxSamplersPerShaderStage } });
  attachTable(device);
  return device;
}

const perDevice = new WeakMap<GPUDevice, { renderer: Renderer; textures: BindlessTextures; options: Required<BindlessOptions> }>();

/**
 * The bindless textures of `renderer`, a WebGPURenderer initialised on WebGPU; made at the first call, which `options`
 * configure. A device has them for one renderer, since a pass binds one resource table.
 */
export function bindless(renderer: Renderer, options: BindlessOptions = {}): BindlessTextures {
  const device = deviceOf(renderer);
  const { maxSampledTexturesPerShaderStage, maxSamplersPerShaderStage } = device.limits;
  const limit = Math.min(maxSampledTexturesPerShaderStage, maxSamplersPerShaderStage);
  // What `options` give on this device: tables only where it has them, and resource tables reserve nothing. A reserve is
  // checked either way, so that a page that runs with tables also runs without.
  const effective = ({ tables = true, reserve = 4 }: BindlessOptions): Required<BindlessOptions> => {
    if (!(Number.isInteger(reserve) && reserve >= 0 && reserve < limit))
      throw new Error(`@drawcall/bindless: reserve ${reserve} must be a whole number below the ${limit} textures and samplers a shader may sample`);
    const tabled = tables && tableOf(device) !== undefined;
    return { tables: tabled, reserve: tabled ? 0 : reserve };
  };
  const existing = perDevice.get(device);
  if (existing) {
    if (existing.renderer !== renderer) throw new Error("@drawcall/bindless: this device's bindless textures belong to another renderer");
    const asked = effective({ tables: options.tables ?? existing.options.tables, reserve: options.reserve ?? existing.options.reserve });
    if (asked.tables !== existing.options.tables || asked.reserve !== existing.options.reserve)
      throw new Error(`@drawcall/bindless: this renderer's textures were made with ${JSON.stringify(existing.options)}, not ${JSON.stringify(options)}`);
    return existing.textures;
  }
  const made = effective(options);
  const table = made.tables ? tableOf(device) : undefined;
  const textures = table ? new ResourceTableTextures(renderer, table) : new ArrayTextures(renderer, limit - made.reserve);
  perDevice.set(device, { renderer, textures, options: made });
  return textures;
}
