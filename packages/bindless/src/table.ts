import { Fn, wgslFn } from "three/tsl";
import type { Node, Renderer, Texture } from "three/webgpu";
import { bytesOf, deviceOf, extentOf, gpuTextureOf, samplerOf } from "./gpu.js";
import type { BindlessTextures } from "./bindless.js";

// WebGPU resource tables: every texture and sampler in one table that any shader indexes, so a handle names a table
// slot of each and sampling is one lookup. Draft API, behind a flag in Chrome.

/** The feature that enables sampling resource tables, and the WGSL extension a shader then enables. */
const FEATURES = [
  { feature: "sampling-resource-table", extension: "resource_table" },
  { feature: "chromium-experimental-sampling-resource-table", extension: "chromium_experimental_resource_table" },
];

/** Slots in the table: textures and samplers, each texture once, each distinct sampler once. */
const SIZE = 4096;

/** The WGSL extension for resource tables on `renderer`'s device, if it has them. */
export function tableExtension(renderer: Renderer): string | undefined {
  const device = deviceOf(renderer);
  return FEATURES.find(({ feature }) => device.features.has(feature))?.extension;
}

export class Table implements BindlessTextures {
  readonly tables = true;
  private readonly device: GPUDevice;
  private readonly table: GPUResourceTable;
  private readonly textures = new Map<number, GPUTexture>();
  private readonly samplers = new Map<string, number>();
  private readonly detach: () => void;

  constructor(
    private readonly renderer: Renderer,
    private readonly extension: string,
    private readonly onDispose: () => void,
  ) {
    this.device = deviceOf(renderer);
    const table = this.device.createResourceTable?.({ size: SIZE, label: "@drawcall/bindless" });
    if (!table) throw new Error("@drawcall/bindless: this browser has the resource table feature but not createResourceTable");
    this.table = table;
    this.detach = attach(this.device, this.table);
  }

  get byteLength(): number {
    let bytes = 0;
    for (const t of this.textures.values()) bytes += bytesOf(t.format, t.width, t.height, t.mipLevelCount);
    return bytes;
  }

  register(texture: Texture): number {
    const source = gpuTextureOf(this.renderer, texture);
    // A copy of its own, so that the texture may be disposed once registered, as with texture arrays.
    const copy = this.device.createTexture({
      label: `@drawcall/bindless ${texture.name}`,
      format: source.format,
      size: { width: source.width, height: source.height },
      mipLevelCount: source.mipLevelCount,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const encoder = this.device.createCommandEncoder({ label: "@drawcall/bindless register" });
    for (let level = 0; level < source.mipLevelCount; level++)
      encoder.copyTextureToTexture({ texture: source, mipLevel: level }, { texture: copy, mipLevel: level }, extentOf(source, level));
    this.device.queue.submit([encoder.finish()]);
    const slot = this.insert(copy, texture);
    this.textures.set(slot, copy);
    return (this.samplerSlot(texture) << 16) | slot;
  }

  release(handle: number): void {
    const slot = handle & 0xffff;
    const texture = this.textures.get(slot);
    if (!texture) throw new Error(`@drawcall/bindless: handle ${handle} is not registered`);
    this.table.remove(slot);
    texture.destroy();
    this.textures.delete(slot);
  }

  sample(handle: Node<"uint">, uv: Node<"vec2">): Node<"vec4"> {
    return Fn((builder: unknown) => {
      if (!isWGSL(builder)) throw new Error("@drawcall/bindless: resource tables need WebGPU's WGSL shaders");
      if (builder.shaderStage !== "fragment") throw new Error("@drawcall/bindless: textures are sampled by handle in fragment shaders only");
      builder.enableDirective(this.extension);
      // A WGSL function's result is untyped in @types/three; its declaration above returns vec4f.
      return tableSample({ handle, uv }) as Node<"vec4">;
    })();
  }

  dispose(): void {
    for (const texture of this.textures.values()) texture.destroy();
    this.textures.clear();
    this.detach();
    this.table.destroy();
    this.onDispose();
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
      throw new Error(`@drawcall/bindless: no free slot for texture "${texture.name}" in the resource table of ${SIZE}`, { cause: error });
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
  shaderStage: string;
  enableDirective(name: string): void;
}

const isWGSL = (builder: unknown): builder is WGSLBuilder => typeof builder === "object" && builder !== null && "enableDirective" in builder;

/**
 * Make every pipeline `device` creates from now on able to use the table, and bind it to every pass: three creates
 * its pipelines and passes itself, and a pipeline that uses the table needs both. Passes in render bundles get none.
 * Returns what undoes it for pipelines and passes created afterwards.
 */
function attach(device: GPUDevice, table: GPUResourceTable): () => void {
  const { createPipelineLayout: ownLayout, createCommandEncoder: ownEncoder } = device;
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
      compute.setResourceTable?.(table);
      return compute;
    };
    return encoder;
  };
  return () => Object.assign(device, { createPipelineLayout: ownLayout, createCommandEncoder: ownEncoder });
}
