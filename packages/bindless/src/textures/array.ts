import { Fn, If, dFdx, dFdy, texture as textureNode, vec2, vec4 } from "three/tsl";
import { ExternalTexture, type Node, type Renderer, type Texture, type TextureNode } from "three/webgpu";
import { Blitter } from "../blit.js";
import { bytesOf, destroyLater, deviceOf, extentOf, gpuTextureOf, isCompressed, mipLevels, samplerOf } from "../gpu.js";
import type { BindlessTextures } from "../bindless.js";

// The polyfill: textures of one format, size and sampler share a texture array, a bucket, and a handle names a bucket
// and a layer. Sampling branches on the bucket, so each pixel reads one texture.

/**
 * Texture arrays grow by this factor to hold more layers, copying the layers they hold, and shrink to the layers they
 * hold when a shader samples them: registering every texture before the first draw leaves no layer free.
 */
const GROWTH = 2;
const FIRST_CAPACITY = 4;

interface Bucket {
  key: string;
  format: GPUTextureFormat;
  width: number;
  height: number;
  levels: number;
  texture: GPUTexture;
  /** The array as three binds it, swapped for a new one when the array grows. */
  node: TextureNode;
  /** Whether each layer holds a texture. */
  used: boolean[];
}

export class ArrayTextures implements BindlessTextures {
  readonly tables = false;
  private readonly device: GPUDevice;
  private readonly blitter: Blitter;
  private readonly buckets: Bucket[] = [];

  constructor(
    private readonly renderer: Renderer,
    /** The buckets a shader may sample, each one texture and one sampler. */
    private readonly maxBuckets: number,
  ) {
    this.device = deviceOf(renderer);
    this.blitter = new Blitter(this.device);
  }

  get byteLength(): number {
    return this.buckets.reduce((sum, b) => sum + bytesOf(b.format, b.width, b.height, b.levels) * b.texture.depthOrArrayLayers, 0);
  }

  register(texture: Texture): number {
    const source = gpuTextureOf(this.renderer, texture);
    const compressed = isCompressed(source.format);
    // Uncompressed textures are stretched to the smallest power-of-two square that holds them, with every mip level;
    // nothing renders to compressed ones, so they keep their size and levels and share buckets only of that size. A
    // sampler without mipmaps reads only the first level, so a layer holds only that.
    const size = 2 ** Math.ceil(Math.log2(Math.max(source.width, source.height)));
    const sampler = samplerOf(texture);
    const mipmapped = sampler.lodMaxClamp !== 0;
    const width = compressed ? source.width : size,
      height = compressed ? source.height : size,
      levels = !mipmapped ? 1 : compressed ? source.mipLevelCount : mipLevels(size);
    if (Math.max(width, height) > this.device.limits.maxTextureDimension2D)
      throw new Error(`@drawcall/bindless: texture "${texture.name}" needs ${size}² texels, above this device's ${this.device.limits.maxTextureDimension2D}`);
    const key = `${source.format} ${width}x${height} ${levels} ${JSON.stringify(sampler)}`;
    const index = this.bucketFor(key, texture, source.format, width, height, levels);
    const bucket = this.buckets[index];
    const layer = this.layerIn(bucket);
    const encoder = this.device.createCommandEncoder({ label: "@drawcall/bindless register" });
    if (source.width === width && source.height === height && source.mipLevelCount >= levels)
      for (let level = 0; level < levels; level++)
        encoder.copyTextureToTexture(
          { texture: source, mipLevel: level },
          { texture: bucket.texture, mipLevel: level, origin: { x: 0, y: 0, z: layer } },
          extentOf(source, level),
        );
    else this.blitter.blit(encoder, source, sampler.magFilter ?? "linear", bucket.texture, layer);
    this.device.queue.submit([encoder.finish()]);
    return (index << 16) | layer;
  }

  release(handle: number): void {
    const bucket = this.buckets[handle >>> 16];
    const layer = handle & 0xffff;
    if (!bucket?.used[layer]) throw new Error(`@drawcall/bindless: handle ${handle} is not registered`);
    bucket.used[layer] = false;
  }

  sample(handle: Node<"uint">, uv: Node<"vec2">): Node<"vec4"> {
    // Built with the material, which so samples the buckets there are then.
    return Fn((builder: unknown) => {
      if (Reflect.get(Object(builder), "shaderStage") !== "fragment")
        throw new Error("@drawcall/bindless: textures are sampled by handle in fragment shaders only");
      if (!this.buckets.length) throw new Error("@drawcall/bindless: sampling before any texture was registered");
      for (const bucket of this.buckets) if (bucket.used.length < bucket.texture.depthOrArrayLayers) this.resize(bucket, Math.max(1, bucket.used.length));
      const layer = handle.bitAnd(0xffff);
      // Branches pick the bucket per pixel, where derivatives are undefined: every sample takes the gradients of `uv`,
      // as the hardware would, computed into variables before them, since TSL would otherwise inline them in each branch.
      const dx = vec2(0).toVar(),
        dy = vec2(0).toVar();
      dx.assign(dFdx(uv));
      dy.assign(dFdy(uv));
      const read = (bucket: Bucket) => bucket.node.sample(uv).depth(layer).grad(dx, dy);
      if (this.buckets.length === 1) return read(this.buckets[0]);
      const bucket = handle.shiftRight(16);
      const color = vec4(0).toVar();
      let chain = If(bucket.equal(0), () => void color.assign(read(this.buckets[0])));
      for (let i = 1; i < this.buckets.length; i++) chain = chain.ElseIf(bucket.equal(i), () => void color.assign(read(this.buckets[i])));
      return color;
    })();
  }

  dispose(): void {
    for (const bucket of this.buckets) {
      destroyLater(bucket.texture);
      bucket.node.value.dispose();
    }
    this.buckets.length = 0;
  }

  private bucketFor(key: string, texture: Texture, format: GPUTextureFormat, width: number, height: number, levels: number): number {
    const found = this.buckets.findIndex((bucket) => bucket.key === key);
    if (found >= 0) return found;
    if (this.buckets.length >= this.maxBuckets)
      throw new Error(
        `@drawcall/bindless: texture "${texture.name}" needs a texture array of its own (${key}), beyond the ${this.maxBuckets} a shader may sample; ` +
          "give textures fewer distinct formats, sizes and samplers, or lower `reserve`",
      );
    const gpu = this.arrayTexture(format, width, height, levels, FIRST_CAPACITY);
    const bucket: Bucket = { key, format, width, height, levels, texture: gpu, node: textureNode(this.wrap(gpu, texture)), used: [] };
    this.buckets.push(bucket);
    return this.buckets.length - 1;
  }

  /** A free layer of `bucket`, which grows the array when it has none. */
  private layerIn(bucket: Bucket): number {
    let layer = bucket.used.indexOf(false);
    if (layer < 0) {
      layer = bucket.used.length;
      const capacity = bucket.texture.depthOrArrayLayers;
      const max = this.device.limits.maxTextureArrayLayers;
      if (layer === max) throw new Error(`@drawcall/bindless: a texture array holds at most ${max} textures on this device (${bucket.key})`);
      if (layer === capacity) this.resize(bucket, Math.min(max, capacity * GROWTH));
    }
    bucket.used[layer] = true;
    return layer;
  }

  /** Move `bucket` to an array of `layers` layers, copying the layers both have. */
  private resize(bucket: Bucket, layers: number): void {
    const old = bucket.texture;
    const grown = this.arrayTexture(bucket.format, bucket.width, bucket.height, bucket.levels, layers);
    const encoder = this.device.createCommandEncoder({ label: "@drawcall/bindless resize" });
    for (let level = 0; level < bucket.levels; level++)
      encoder.copyTextureToTexture(
        { texture: old, mipLevel: level },
        { texture: grown, mipLevel: level },
        extentOf(old, level, Math.min(layers, old.depthOrArrayLayers)),
      );
    this.device.queue.submit([encoder.finish()]);
    destroyLater(old);
    const wrapper = bucket.node.value;
    bucket.node.value = this.wrap(grown, wrapper);
    wrapper.dispose();
    bucket.texture = grown;
  }

  private arrayTexture(format: GPUTextureFormat, width: number, height: number, levels: number, layers: number): GPUTexture {
    let usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST;
    if (!isCompressed(format)) usage |= GPUTextureUsage.RENDER_ATTACHMENT;
    return this.device.createTexture({
      label: `@drawcall/bindless ${format} ${width}x${height}`,
      format,
      size: { width, height, depthOrArrayLayers: layers },
      mipLevelCount: levels,
      usage,
    });
  }

  /** `gpu` as a three texture array, sampled as `like` asks. */
  private wrap(gpu: GPUTexture, like: Texture): ExternalTexture {
    const wrapper = new ExternalTexture(gpu);
    wrapper.isArrayTexture = true;
    wrapper.wrapS = like.wrapS;
    wrapper.wrapT = like.wrapT;
    wrapper.magFilter = like.magFilter;
    wrapper.minFilter = like.minFilter;
    wrapper.anisotropy = like.anisotropy;
    return wrapper;
  }
}
