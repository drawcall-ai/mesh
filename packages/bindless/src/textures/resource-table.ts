/// <reference path="../webgpu.d.ts" />
import { Fn, wgslFn } from "three/tsl";
import type { Node, Renderer, Texture } from "three/webgpu";
import { bytesOf, extentOf } from "../formats.ts";
import { destroyLater, deviceOf, gpuTextureOf, requireFragment, samplerOf } from "../three.ts";
import type { BindlessTextures } from "../bindless.ts";

// WebGPU resource tables: every texture and sampler in one table that any shader indexes, so a handle names a table
// slot of each and sampling is one lookup. Draft API, behind a flag in Chrome.

/** The device feature that enables sampling resource tables, and the WGSL extension a shader then enables. */
const FEATURE = "chromium-experimental-sampling-resource-table";
const EXTENSION = "chromium_experimental_resource_table";

/** Slots in the table: textures and samplers, each texture once, each distinct sampler once. */
const SIZE = 4096;

const tableOfDevice = new WeakMap<GPUDevice, GPUResourceTable>();

/**
 * Give `device` a resource table, which every pipeline and pass it makes from then on uses, if it samples them: before
 * three makes any, which a table cannot reach afterwards.
 */
export function attachTable(device: GPUDevice): void {
  if (!device.features.has(FEATURE)) return;
  const table = device.createResourceTable?.({ size: SIZE, label: "@drawcall/mesh bindless" });
  if (!table) throw new Error("@drawcall/mesh: this browser has the resource table feature but not createResourceTable");
  bindEverywhere(device, table);
  tableOfDevice.set(device, table);
}

/** The resource table `attachTable` gave `device`, if any. */
export const tableOf = (device: GPUDevice): GPUResourceTable | undefined => tableOfDevice.get(device);

export class ResourceTableTextures implements BindlessTextures {
  readonly tables = true;
  private readonly device: GPUDevice;
  private readonly textures = new Map<number, GPUTexture>();
  private readonly samplers = new Map<string, number>();

  constructor(
    private readonly renderer: Renderer,
    private readonly table: GPUResourceTable,
  ) {
    this.device = deviceOf(renderer);
  }

  get byteLength(): number {
    let bytes = 0;
    for (const t of this.textures.values()) bytes += bytesOf(t.format, t.width, t.height, t.mipLevelCount);
    return bytes;
  }

  register(texture: Texture): number {
    const source = gpuTextureOf(this.renderer, texture);
    const sampler = this.samplerSlot(texture);
    // A copy of its own, so that the texture may be disposed once registered, as with texture arrays.
    const copy = this.device.createTexture({
      label: `@drawcall/mesh bindless ${texture.name}`,
      format: source.format,
      size: { width: source.width, height: source.height },
      mipLevelCount: source.mipLevelCount,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const encoder = this.device.createCommandEncoder({ label: "@drawcall/mesh bindless register" });
    for (let level = 0; level < source.mipLevelCount; level++)
      encoder.copyTextureToTexture({ texture: source, mipLevel: level }, { texture: copy, mipLevel: level }, extentOf(source, level));
    this.device.queue.submit([encoder.finish()]);
    let slot: number;
    try {
      slot = this.insert(copy, texture);
    } catch (error) {
      // Nothing has bound it.
      copy.destroy();
      throw error;
    }
    this.textures.set(slot, copy);
    return (sampler << 16) | slot;
  }

  release(handle: number): void {
    const slot = handle & 0xffff;
    const texture = this.textures.get(slot);
    if (!texture) throw new Error(`@drawcall/mesh: handle ${handle} is not registered`);
    this.table.remove(slot);
    destroyLater(texture);
    this.textures.delete(slot);
  }

  sample(handle: Node<"uint">, uv: Node<"vec2">): Node<"vec4"> {
    return Fn((builder: unknown) => {
      if (!isWGSL(builder)) throw new Error("@drawcall/mesh: resource tables need WebGPU's WGSL shaders");
      requireFragment(builder);
      builder.enableDirective(EXTENSION);
      // A WGSL function's result is untyped in @types/three; its declaration above returns vec4f.
      return tableSample({ handle, uv }) as Node<"vec4">;
    })();
  }

  /** Free every texture; samplers stay. The table stays bound, since every pipeline the device made holds on to it. */
  dispose(): void {
    for (const slot of [...this.textures.keys()]) this.release(slot);
  }

  private samplerSlot(texture: Texture): number {
    const descriptor = samplerOf(texture);
    const key = JSON.stringify(descriptor);
    let slot = this.samplers.get(key);
    if (slot === undefined) {
      slot = this.insert(this.device.createSampler(descriptor), texture);
      this.samplers.set(key, slot);
    }
    return slot;
  }

  private insert(resource: GPUTexture | GPUSampler, texture: Texture): number {
    try {
      return this.table.insert(resource);
    } catch (error) {
      throw new Error(`@drawcall/mesh: the resource table of ${SIZE} slots did not take texture "${texture.name}"`, { cause: error });
    }
  }
}

/** A texture of the table sampled by a handle of `(sampler slot << 16) | texture slot`: one lookup of each. */
const tableSample = wgslFn(`
fn bindlessTableSample(handle: u32, uv: vec2f) -> vec4f {
  return textureSample(getResource<texture_2d<f32>>(handle & 0xffffu), getResource<sampler>(handle >> 16u), uv);
}`);

/** The parts of three's WGSL node builder a table sample uses, which its types leave out. */
interface WGSLBuilder {
  enableDirective(name: string): void;
}

const isWGSL = (builder: unknown): builder is WGSLBuilder => typeof builder === "object" && builder !== null && "enableDirective" in builder;

/**
 * Make every pipeline `device` creates from now on able to use the table, and bind it to every pass: three creates
 * its pipelines and passes itself, and a pipeline that uses the table needs both, for as long as it is used. Passes in
 * render bundles get none.
 */
function bindEverywhere(device: GPUDevice, table: GPUResourceTable): void {
  const createPipelineLayout = device.createPipelineLayout.bind(device);
  device.createPipelineLayout = (descriptor) => createPipelineLayout({ ...descriptor, usesResourceTable: true });
  const createCommandEncoder = device.createCommandEncoder.bind(device);
  device.createCommandEncoder = (descriptor) => {
    const encoder = createCommandEncoder(descriptor);
    const beginRenderPass = encoder.beginRenderPass.bind(encoder);
    encoder.beginRenderPass = (pass) => beginRenderPass({ ...pass, resourceTable: table });
    const beginComputePass = encoder.beginComputePass.bind(encoder);
    encoder.beginComputePass = (pass) => {
      const compute = beginComputePass(pass);
      compute.setResourceTable(table);
      return compute;
    };
    return encoder;
  };
}
