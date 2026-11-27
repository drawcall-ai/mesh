import { ASTC4x4Encoder, BC4Encoder, BC7Encoder, type Encoder } from "gputex";
import { blockFormatOf, type BlockFormat, type TextureData, type TextureImage } from "@drawcall/merge";

// Table textures as GPU blocks, encoded by gputex's compute shaders: each image is uploaded once, its missing mip
// levels averaged on the GPU, sRGB colour as linear light, and every level encoded from there. BC7 and ASTC 4x4 both
// take a byte per texel, a quarter of RGBA8; BC4, for one channel, half a byte.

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

/** gputex's encoders and a mip pipeline per view format on one device, until `destroy`. */
export class BlockEncoder {
  /** The block format every table texture is encoded in. */
  readonly format: BlockFormat;
  private readonly encoders = new Map<"bc7" | "bc4" | "astc", Encoder>();
  private readonly sampler: GPUSampler;
  /** How many encodes are under way, and the starts of those waiting for one to end. */
  private running = 0;
  private readonly waiting: (() => void)[] = [];

  private constructor(
    private readonly device: GPUDevice,
    private readonly halving: Record<"rgba8unorm" | "rgba8unorm-srgb", GPURenderPipeline>,
    format: BlockFormat,
  ) {
    this.format = format;
    this.sampler = device.createSampler({ minFilter: "linear", magFilter: "linear" });
  }

  /** An encoder on `device` to `format`, by default the one it samples, its pipelines compiled. */
  static async on(device: GPUDevice, format: BlockFormat = blockFormatOf(device.features)): Promise<BlockEncoder> {
    const module = device.createShaderModule({ code: HALVE });
    const pipeline = (format: GPUTextureFormat) =>
      device.createRenderPipelineAsync({ layout: "auto", vertex: { module }, fragment: { module, targets: [{ format }] } });
    const [unorm, srgb] = await Promise.all([pipeline("rgba8unorm"), pipeline("rgba8unorm-srgb")]);
    const encoder = new BlockEncoder(device, { rgba8unorm: unorm, "rgba8unorm-srgb": srgb }, format);
    await Promise.all(
      encoder.format === "astc" ? [encoder.encoderFor("astc").ready()] : [encoder.encoderFor("bc7").ready(), encoder.encoderFor("bc4").ready()],
    );
    return encoder;
  }

  /**
   * `image` as GPU blocks: each of its mip levels, those it is given uploaded and the rest averaged from the last.
   * Up to RUNNING images encode at once, their work submitted back to back and their blocks read back side by side
   * rather than one round trip after another; the cap bounds the GPU memory a load takes.
   */
  async encode(image: TextureImage): Promise<TextureData> {
    // A finished encode hands its place to the next waiting.
    if (this.running === RUNNING) await new Promise<void>((start) => this.waiting.push(start));
    else this.running++;
    try {
      return await this.encodeNow(image);
    } finally {
      const next = this.waiting.shift();
      if (next) next();
      else this.running--;
    }
  }

  private async encodeNow({ pixels, levels, opaque, ...image }: TextureImage): Promise<TextureData> {
    const { device } = this;
    const { width, height, srgb, channels } = image;
    const view = srgb ? "rgba8unorm-srgb" : "rgba8unorm";
    const texture = device.createTexture({
      size: { width, height },
      format: "rgba8unorm",
      viewFormats: [view],
      mipLevelCount: levels,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    try {
      pixels.forEach((level, mipLevel) => {
        const size = { width: Math.max(1, width >> mipLevel), height: Math.max(1, height >> mipLevel) };
        if (level instanceof Uint8Array) device.queue.writeTexture({ texture, mipLevel }, level, { bytesPerRow: size.width * 4 }, size);
        else device.queue.copyExternalImageToTexture({ source: level }, { texture, mipLevel }, size);
      });
      const commands = device.createCommandEncoder();
      for (let level = pixels.length; level < levels; level++) {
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
      const kind = this.format === "astc" ? "astc" : channels === 1 ? "bc4" : "bc7";
      const { levels: encoded } = await this.encoderFor(kind).encodeMipChainFromTexture(texture, { opaque });
      return { ...image, levels: encoded.map(({ data }) => data) };
    } finally {
      texture.destroy();
    }
  }

  private encoderFor(kind: "bc7" | "bc4" | "astc"): Encoder {
    let encoder = this.encoders.get(kind);
    if (!encoder) {
      const { device } = this;
      encoder = kind === "bc7" ? new BC7Encoder({ device }) : kind === "bc4" ? new BC4Encoder({ device }) : new ASTC4x4Encoder({ device });
      this.encoders.set(kind, encoder);
    }
    return encoder;
  }

  destroy(): void {
    for (const encoder of this.encoders.values()) encoder.destroy();
    this.encoders.clear();
  }
}
