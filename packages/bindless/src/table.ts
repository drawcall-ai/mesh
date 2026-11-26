import { Node, type NodeBuilder, type Renderer, type Texture } from "three/webgpu";
import { bytesOf, deviceOf, extentOf, gpuTextureOf, samplerOf } from "./gpu.js";
import type { Storage } from "./storage.js";

// WebGPU resource tables: every texture and sampler in one table that any shader indexes, so a handle names a table
// slot of each and sampling is one lookup. Draft API, behind a flag in Chrome.

/** The resource table API, which @webgpu/types does not have yet. */
interface ResourceTable {
  insert(resource: GPUTexture | GPUTextureView | GPUSampler): number;
  remove(slot: number): void;
  destroy(): void;
}

type TableDevice = GPUDevice & { createResourceTable(descriptor: { size: number; label?: string }): ResourceTable };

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

export class Table implements Storage {
  readonly tables = true;
  private readonly device: TableDevice;
  private readonly table: ResourceTable;
  private readonly textures = new Map<number, GPUTexture>();
  private readonly samplers = new Map<string, number>();
  private readonly detach: () => void;

  constructor(
    private readonly renderer: Renderer,
    private readonly extension: string,
  ) {
    this.device = deviceOf(renderer) as TableDevice;
    this.table = this.device.createResourceTable({ size: SIZE, label: "@drawcall/bindless" });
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
    return new TableSample(handle, uv, this.extension) as unknown as Node<"vec4">;
  }

  dispose(): void {
    for (const texture of this.textures.values()) texture.destroy();
    this.textures.clear();
    this.detach();
    this.table.destroy();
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

/** One lookup of a texture and sampler in the table, by a handle of `(sampler slot << 16) | texture slot`. */
class TableSample extends Node {
  static get type(): string {
    return "TableSample";
  }

  constructor(
    private readonly handle: Node<"uint">,
    private readonly uv: Node<"vec2">,
    private readonly extension: string,
  ) {
    super("vec4");
  }

  override generate(builder: NodeBuilder, output?: string | null): string {
    if (!isWGSL(builder)) throw new Error("@drawcall/bindless: resource tables need WebGPU's WGSL shaders");
    if (builder.shaderStage !== "fragment") throw new Error("@drawcall/bindless: textures are sampled by handle in fragment shaders only");
    builder.enableDirective(this.extension);
    const handle = this.handle.build(builder, "uint"),
      uv = this.uv.build(builder, "vec2");
    const snippet = `textureSample( getResource<texture_2d<f32>>( ${handle} & 0xffffu ), getResource<sampler>( ${handle} >> 16u ), ${uv} )`;
    return builder.format(snippet, "vec4", output ?? "vec4");
  }
}

/** The parts of three's WGSL node builder a table sample uses, which its types leave out. */
interface WGSLBuilder {
  shaderStage: string;
  enableDirective(name: string): void;
  format(snippet: string, fromType: string, toType: string): string;
}

const isWGSL = (builder: NodeBuilder): builder is NodeBuilder & WGSLBuilder => "enableDirective" in builder;

/**
 * Make every pipeline `device` creates from now on able to use the table, and bind it to every pass: three creates
 * its pipelines and passes itself, and a pipeline that uses the table needs both. Passes in render bundles get none.
 * Returns what undoes it for pipelines and passes created afterwards.
 */
function attach(device: GPUDevice, table: ResourceTable): () => void {
  const { createPipelineLayout: ownLayout, createCommandEncoder: ownEncoder } = device;
  const createPipelineLayout = device.createPipelineLayout.bind(device);
  device.createPipelineLayout = (descriptor) => createPipelineLayout({ ...descriptor, usesResourceTable: true } as GPUPipelineLayoutDescriptor);
  const createCommandEncoder = device.createCommandEncoder.bind(device);
  device.createCommandEncoder = (descriptor) => {
    const encoder = createCommandEncoder(descriptor);
    const beginRenderPass = encoder.beginRenderPass.bind(encoder);
    encoder.beginRenderPass = (pass) => beginRenderPass({ ...pass, resourceTable: table } as GPURenderPassDescriptor);
    const beginComputePass = encoder.beginComputePass.bind(encoder);
    encoder.beginComputePass = (pass) => {
      const compute = beginComputePass(pass);
      Reflect.apply(Reflect.get(compute, "setResourceTable"), compute, [table]);
      return compute;
    };
    return encoder;
  };
  return () => Object.assign(device, { createPipelineLayout: ownLayout, createCommandEncoder: ownEncoder });
}
