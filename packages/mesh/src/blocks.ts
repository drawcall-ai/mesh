import { ASTC4x4Encoder, BC7Encoder, type Encoder } from "gputex";
import { blockFormatOf, type BlockFormat, type TextureData, type TextureImage } from "@drawcall/merge";

// Table textures as GPU blocks, encoded by gputex's compute shaders: each image is uploaded once, its missing mip
// levels averaged on the GPU, sRGB colour as linear light, and every level encoded from there. BC7 and ASTC 4x4 both
// take a byte per texel, a quarter of RGBA8.

/** Draws a texture's mip level from the one above: each texel the bilinear sample between the four above it, their mean. */
const HALVE = /* wgsl */ `
@group(0) @binding(0) var above: texture_2d<f32>;
@group(0) @binding(1) var linear: sampler;

struct Varyings {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
}

@vertex
fn vertex(@builtin(vertex_index) i: u32) -> Varyings {
  let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return Varyings(vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), uv);
}

@fragment
fn fragment(in: Varyings) -> @location(0) vec4f {
  return textureSampleLevel(above, linear, in.uv, 0.0);
}
`;

/** Images encoded at once. */
const RUNNING = 8;

/** gputex's encoder of a block format and a mip pipeline per view format on one device, until `destroy`. */
export class BlockEncoder {
  private readonly sampler: GPUSampler;
  /** How many encodes are under way, and the starts of those waiting for one to end. */
  private running = 0;
  private readonly waiting: (() => void)[] = [];
  /** The first GPU error of the encodes under way, settled once the last of them ends (see `encode`). */
  private failure = Promise.withResolvers<GPUError | null>();

  private constructor(
    private readonly device: GPUDevice,
    private readonly halving: Record<"rgba8unorm" | "rgba8unorm-srgb", GPURenderPipeline>,
    /** The block format every table texture is encoded in. */
    readonly format: BlockFormat,
    private readonly encoder: Encoder,
  ) {
    this.sampler = device.createSampler({ minFilter: "linear", magFilter: "linear" });
  }

  /** An encoder on `device` to the block format it samples, its pipelines compiled. */
  static async on(device: GPUDevice): Promise<BlockEncoder> {
    const format = blockFormatOf(device.features);
    const module = device.createShaderModule({ code: HALVE });
    const pipeline = (format: GPUTextureFormat) =>
      device.createRenderPipelineAsync({ layout: "auto", vertex: { module }, fragment: { module, targets: [{ format }] } });
    const [unorm, srgb] = await Promise.all([pipeline("rgba8unorm"), pipeline("rgba8unorm-srgb")]);
    const encoder = format === "bc7" ? new BC7Encoder({ device }) : new ASTC4x4Encoder({ device });
    await encoder.ready();
    return new BlockEncoder(device, { rgba8unorm: unorm, "rgba8unorm-srgb": srgb }, format, encoder);
  }

  /**
   * `image` as GPU blocks: each of its mip levels, its first uploaded and the rest averaged from it; its bitmap, if
   * it has one, closed. Up to RUNNING images encode at once, their work submitted back to back and their blocks read
   * back side by side rather than one round trip after another; the cap bounds the GPU memory encoding takes.
   * A device's error scopes catch whatever runs while they are open, so encodes that overlap share one, from the first
   * to start to the last to end, and its first GPU error, which WebGPU otherwise only logs, fails them all, winning
   * over an encode's own error, which may follow from it.
   */
  async encode(image: TextureImage): Promise<TextureData> {
    // A finished encode hands its place, in the same scope, to the next waiting.
    if (this.running === RUNNING) await new Promise<void>((start) => this.waiting.push(start));
    else if (this.running++ === 0) {
      this.device.pushErrorScope("out-of-memory");
      this.device.pushErrorScope("validation");
    }
    const failure = this.failure.promise;
    const encoded = this.encodeNow(image);
    await encoded.catch(() => {});
    const next = this.waiting.shift();
    if (next) next();
    else if (--this.running === 0) this.closeScope();
    const error = await failure;
    if (error) throw new Error(`@drawcall/mesh: the GPU failed while compressing textures: ${error.message}`);
    return encoded;
  }

  /** Close the scope of the encodes that just ended, settling their failure, for the next to open one of their own. */
  private closeScope(): void {
    // Validation's scope is the inner one.
    const errors = [this.device.popErrorScope(), this.device.popErrorScope()];
    this.failure.resolve(Promise.all(errors).then(([invalid, outOfMemory]) => invalid ?? outOfMemory));
    this.failure = Promise.withResolvers();
  }

  private async encodeNow({ pixels, levels, opaque, ...image }: TextureImage): Promise<TextureData> {
    const { device } = this;
    const { width, height, srgb } = image;
    const view = srgb ? "rgba8unorm-srgb" : "rgba8unorm";
    const texture = device.createTexture({
      size: { width, height },
      format: "rgba8unorm",
      viewFormats: [view],
      mipLevelCount: levels,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    try {
      if (pixels instanceof Uint8Array) device.queue.writeTexture({ texture }, pixels, { bytesPerRow: width * 4 }, { width, height });
      else device.queue.copyExternalImageToTexture({ source: pixels }, { texture }, { width, height });
      const commands = device.createCommandEncoder();
      for (let level = 1; level < levels; level++) {
        const pipeline = this.halving[view];
        const bindGroup = device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: texture.createView({ format: view, baseMipLevel: level - 1, mipLevelCount: 1 }) },
            { binding: 1, resource: this.sampler },
          ],
        });
        const pass = commands.beginRenderPass({
          colorAttachments: [{ view: texture.createView({ format: view, baseMipLevel: level, mipLevelCount: 1 }), loadOp: "clear", storeOp: "store" }],
        });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.draw(3);
        pass.end();
      }
      device.queue.submit([commands.finish()]);
      const { levels: encoded } = await this.encoder.encodeMipChainFromTexture(texture, { opaque });
      return { ...image, levels: encoded.map(({ data }) => data) };
    } finally {
      texture.destroy();
      if (!(pixels instanceof Uint8Array)) pixels.close();
    }
  }

  destroy(): void {
    this.encoder.destroy();
  }
}
