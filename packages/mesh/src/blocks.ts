import { ASTC4x4Encoder, BC7Encoder, type Encoder } from "gputex";
import { blockFormatOf, type BlockFormat, type TextureData, type TextureHeader } from "@drawcall/merge";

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

/** The most textures one round encodes. */
const ROUND = 8;

/** gputex's encoder of a block format and a mip pipeline per view format on a device it owns, until `destroy`. */
export class BlockEncoder {
  private readonly sampler: GPUSampler;
  /** How many encodes the open round has taken. */
  private admitted = 0;
  /** How many of them are under way. */
  private running = 0;
  /** The starts of the encodes waiting for a round. */
  private readonly waiting: (() => void)[] = [];
  /** The open round's first GPU error, settled once its last encode ends (see `encode`). */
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

  /** An encoder to the block format `device` samples, its pipelines compiled; it owns `device`, destroying it if it fails. */
  static async on(device: GPUDevice): Promise<BlockEncoder> {
    try {
      const format = blockFormatOf(device.features);
      const module = device.createShaderModule({ code: HALVE });
      const pipeline = (format: GPUTextureFormat) =>
        device.createRenderPipelineAsync({ layout: "auto", vertex: { module }, fragment: { module, targets: [{ format }] } });
      const [unorm, srgb] = await Promise.all([pipeline("rgba8unorm"), pipeline("rgba8unorm-srgb")]);
      const encoder = format === "bc7" ? new BC7Encoder({ device }) : new ASTC4x4Encoder({ device });
      await encoder.ready();
      return new BlockEncoder(device, { rgba8unorm: unorm, "rgba8unorm-srgb": srgb }, format, encoder);
    } catch (error) {
      device.destroy();
      throw error;
    }
  }

  /**
   * The texture of `header` as GPU blocks: each of its mip levels, its first, which `decode` gives as RGBA8 texels or a bitmap of them,
   * uploaded and the rest averaged from it.
   * Textures encode in rounds of up to ROUND, in the order asked, their work submitted back to back and their blocks
   * read back side by side rather than one round trip after another; each is decoded only once its round takes it, so
   * that the cap bounds the memory encoding takes. A device's error scopes catch whatever runs while they are open,
   * whoever ran it, so a round shares one: its first GPU error, which WebGPU otherwise only logs, fails every encode of
   * the round, whichever load asked for it, winning over an encode's own error, which may follow from it. A round's
   * encodes end together, with its last. Texels of another size than the header's fail their encode alone.
   */
  async encode(header: TextureHeader, decode: () => Promise<Uint8Array<ArrayBuffer> | ImageBitmap>): Promise<TextureData> {
    const { width, height, name } = header;
    const max = this.device.limits.maxTextureDimension2D;
    // Checked here, as the GPU's own error would fail the whole round.
    if (Math.max(width, height) > max) throw new Error(`@drawcall/mesh: texture "${name}" is ${width}x${height}, above this device's ${max}`);
    // The round that closes takes those waiting.
    if (this.admitted === ROUND) await new Promise<void>((start) => this.waiting.push(start));
    else this.admit();
    const failure = this.failure.promise;
    const encoded = this.encodeNow(header, decode);
    await encoded.catch(() => {});
    if (--this.running === 0) this.closeRound();
    const error = await failure;
    if (error) throw new Error(`@drawcall/mesh: the GPU failed while compressing textures: ${error.message}`);
    return encoded;
  }

  /** Take an encode into the open round, opening it for the first. */
  private admit(): void {
    if (this.admitted === 0) {
      this.device.pushErrorScope("out-of-memory");
      this.device.pushErrorScope("validation");
    }
    this.admitted++;
    this.running++;
  }

  /** Close the round whose encodes just ended, settling their failure, and open the next with those waiting. */
  private closeRound(): void {
    // Validation's scope is the inner one.
    const errors = [this.device.popErrorScope(), this.device.popErrorScope()];
    this.failure.resolve(Promise.all(errors).then(([invalid, outOfMemory]) => invalid ?? outOfMemory));
    this.failure = Promise.withResolvers();
    this.admitted = 0;
    for (const start of this.waiting.splice(0, ROUND)) {
      this.admit();
      start();
    }
  }

  private async encodeNow({ levels, opaque, ...data }: TextureHeader, decode: () => Promise<Uint8Array<ArrayBuffer> | ImageBitmap>): Promise<TextureData> {
    const { device } = this;
    const { width, height, srgb, name } = data;
    const view = srgb ? "rgba8unorm-srgb" : "rgba8unorm";
    const uploaded = device.createTexture({
      size: { width, height },
      format: "rgba8unorm",
      viewFormats: [view],
      mipLevelCount: levels,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    try {
      const source = await decode();
      // Checked here, as the GPU's own error would fail the whole round.
      const [decodedWidth, decodedHeight] = source instanceof Uint8Array ? [width, source.length / (4 * width)] : [source.width, source.height];
      if (decodedWidth !== width || decodedHeight !== height) {
        if (!(source instanceof Uint8Array)) source.close();
        throw new Error(`@drawcall/mesh: texture "${name}" decoded to other than its ${width}x${height} texels`);
      }
      if (source instanceof Uint8Array) device.queue.writeTexture({ texture: uploaded }, source, { bytesPerRow: width * 4 }, { width, height });
      else {
        // Copied as the call is made, so the bitmap is let go at once.
        try {
          device.queue.copyExternalImageToTexture({ source }, { texture: uploaded }, { width, height });
        } finally {
          source.close();
        }
      }
      const commands = device.createCommandEncoder();
      for (let level = 1; level < levels; level++) {
        const pipeline = this.halving[view];
        const bindGroup = device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: uploaded.createView({ format: view, baseMipLevel: level - 1, mipLevelCount: 1 }) },
            { binding: 1, resource: this.sampler },
          ],
        });
        const pass = commands.beginRenderPass({
          colorAttachments: [{ view: uploaded.createView({ format: view, baseMipLevel: level, mipLevelCount: 1 }), loadOp: "clear", storeOp: "store" }],
        });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.draw(3);
        pass.end();
      }
      device.queue.submit([commands.finish()]);
      const { levels: encoded } = await this.encoder.encodeMipChainFromTexture(uploaded, { opaque });
      return { ...data, levels: encoded.map(({ data }) => data) };
    } finally {
      uploaded.destroy();
    }
  }

  /** Destroy the encoder and its device. */
  destroy(): void {
    this.encoder.destroy();
    this.device.destroy();
  }
}
