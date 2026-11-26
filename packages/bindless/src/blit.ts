// Drawing a texture into an array layer: its first mip level stretched over the layer with the texture's magnification
// filter, which resizes it to the layer's size, then each further level averaged down from the one above.

const SHADER = /* wgsl */ `
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var sourceSampler: sampler;

struct Varyings {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
};

// One triangle over the target: uv (0, 0) is its first texel, as it is the source's.
@vertex fn vertex(@builtin(vertex_index) index: u32) -> Varyings {
  let uv = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
  return Varyings(vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), uv);
}

@fragment fn fragment(in: Varyings) -> @location(0) vec4f {
  return textureSampleLevel(source, sourceSampler, in.uv, 0.0);
}`;

/** The pipelines and samplers of one device, a pipeline per target format. */
export class Blitter {
  private readonly module: GPUShaderModule;
  private readonly samplers: Record<GPUFilterMode, GPUSampler>;
  private readonly pipelines = new Map<GPUTextureFormat, GPURenderPipeline>();

  constructor(private readonly device: GPUDevice) {
    this.module = device.createShaderModule({ label: "@drawcall/bindless blit", code: SHADER });
    this.samplers = {
      nearest: device.createSampler({ magFilter: "nearest", minFilter: "nearest" }),
      linear: device.createSampler({ magFilter: "linear", minFilter: "linear" }),
    };
  }

  /** Encode `source` stretched over `layer` of `target` through `filter`, then that layer's every further mip level from the one above. */
  blit(encoder: GPUCommandEncoder, source: GPUTexture, filter: GPUFilterMode, target: GPUTexture, layer: number): void {
    this.draw(encoder, source.createView({ dimension: "2d", baseMipLevel: 0, mipLevelCount: 1 }), filter, target, layer, 0);
    for (let level = 1; level < target.mipLevelCount; level++) {
      const above = target.createView({ dimension: "2d", baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: level - 1, mipLevelCount: 1 });
      this.draw(encoder, above, "linear", target, layer, level);
    }
  }

  private draw(encoder: GPUCommandEncoder, source: GPUTextureView, filter: GPUFilterMode, target: GPUTexture, layer: number, level: number): void {
    const pipeline = this.pipelineFor(target.format);
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: target.createView({ dimension: "2d", baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: level, mipLevelCount: 1 }),
          loadOp: "clear",
          storeOp: "store",
        },
      ],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(
      0,
      this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: source },
          { binding: 1, resource: this.samplers[filter] },
        ],
      }),
    );
    pass.draw(3);
    pass.end();
  }

  private pipelineFor(format: GPUTextureFormat): GPURenderPipeline {
    let pipeline = this.pipelines.get(format);
    if (!pipeline) {
      pipeline = this.device.createRenderPipeline({
        label: `@drawcall/bindless blit ${format}`,
        layout: "auto",
        vertex: { module: this.module },
        fragment: { module: this.module, targets: [{ format }] },
      });
      this.pipelines.set(format, pipeline);
    }
    return pipeline;
  }
}
