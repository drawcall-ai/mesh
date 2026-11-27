import { Fn, If, dFdx, dFdy, texture as textureNode, vec2, vec4 } from "three/tsl";
import { ExternalTexture, type Node, type Renderer, type Texture, type TextureNode } from "three/webgpu";
import { Blitter } from "./blit.js";
import { bytesOf, extentOf, isCompressed, mipLevels } from "../formats.js";
import { destroyLater, deviceOf, gpuTextureOf, requireFragment, samplerOf } from "../three.js";
import type { BindlessTextures } from "../bindless.js";

// The polyfill: textures of one format, size, mip levels and sampler share a texture array, and a handle names an array
// and a layer. Sampling branches on the array, so each pixel reads one texture.

/**
 * Texture arrays grow by this factor to hold more layers, copying the layers they hold, and shrink to their last layer
 * in use when a material compiles: registering every texture before the first draw leaves no layer free.
 */
const GROWTH = 2;
const FIRST_CAPACITY = 4;

interface TextureArray {
  key: string;
  format: GPUTextureFormat;
  width: number;
  height: number;
  levels: number;
  texture: GPUTexture;
  /** The array as three binds it, swapped for a new one when the array is resized. */
  node: TextureNode;
  /** Whether each layer holds a texture. */
  used: boolean[];
}

export class ArrayTextures implements BindlessTextures {
  readonly tables = false;
  private readonly device: GPUDevice;
  private readonly blitter: Blitter;
  private readonly arrays: TextureArray[] = [];

  constructor(
    private readonly renderer: Renderer,
    /** The arrays a shader may sample, each one texture and one sampler. */
    private readonly maxArrays: number,
  ) {
    this.device = deviceOf(renderer);
    this.blitter = new Blitter(this.device);
  }

  get byteLength(): number {
    return this.arrays.reduce((sum, array) => sum + bytesOf(array.format, array.width, array.height, array.levels) * array.texture.depthOrArrayLayers, 0);
  }

  register(texture: Texture): number {
    const source = gpuTextureOf(this.renderer, texture);
    const compressed = isCompressed(source.format);
    // Uncompressed textures are stretched to the smallest power-of-two square that holds them, with every mip level;
    // nothing renders to compressed ones, so they keep their size and levels and share arrays only of that size. A
    // texture three gives no mip levels has only its first, so a layer holds only that.
    const size = 2 ** Math.ceil(Math.log2(Math.max(source.width, source.height)));
    const sampler = samplerOf(texture);
    const mipmapped = source.mipLevelCount > 1;
    const width = compressed ? source.width : size,
      height = compressed ? source.height : size,
      levels = !mipmapped ? 1 : compressed ? source.mipLevelCount : mipLevels(size);
    if (Math.max(width, height) > this.device.limits.maxTextureDimension2D)
      throw new Error(
        `@drawcall/bindless: texture "${texture.name}" needs ${width}x${height} texels, above this device's ${this.device.limits.maxTextureDimension2D}`,
      );
    const key = `${source.format} ${width}x${height} ${levels} ${JSON.stringify(sampler)}`;
    const index = this.arrayFor(key, texture, source.format, width, height, levels);
    const array = this.arrays[index];
    const layer = this.layerIn(array);
    const encoder = this.device.createCommandEncoder({ label: "@drawcall/bindless register" });
    if (source.width === width && source.height === height && source.mipLevelCount >= levels)
      for (let level = 0; level < levels; level++)
        encoder.copyTextureToTexture(
          { texture: source, mipLevel: level },
          { texture: array.texture, mipLevel: level, origin: { x: 0, y: 0, z: layer } },
          extentOf(source, level),
        );
    else this.blitter.blit(encoder, source, sampler, array.texture, layer);
    this.device.queue.submit([encoder.finish()]);
    return (index << 16) | layer;
  }

  release(handle: number): void {
    const array = this.arrays[handle >>> 16];
    const layer = handle & 0xffff;
    if (!array?.used[layer]) throw new Error(`@drawcall/bindless: handle ${handle} is not registered`);
    array.used[layer] = false;
  }

  sample(handle: Node<"uint">, uv: Node<"vec2">): Node<"vec4"> {
    // Built when the material compiles, so it samples the arrays that exist then.
    return Fn((builder: unknown) => {
      requireFragment(builder);
      if (!this.arrays.length) throw new Error("@drawcall/bindless: sampling before any texture was registered");
      // Each array shrinks to its last layer in use; an array stays, and counts toward the limit, until `dispose`.
      for (const array of this.arrays) {
        array.used.length = array.used.lastIndexOf(true) + 1;
        const layers = Math.max(1, array.used.length);
        if (layers < array.texture.depthOrArrayLayers) this.resize(array, layers);
      }
      const layer = handle.bitAnd(0xffff);
      // Branches pick the array per pixel, where derivatives are undefined: every sample takes the gradients of `uv`,
      // as the hardware would, computed into variables before them, since TSL would otherwise inline them in each
      // branch.
      const dx = vec2(0).toVar(),
        dy = vec2(0).toVar();
      dx.assign(dFdx(uv));
      dy.assign(dFdy(uv));
      const read = (array: TextureArray) => array.node.sample(uv).depth(layer).grad(dx, dy);
      if (this.arrays.length === 1) return read(this.arrays[0]);
      const which = handle.shiftRight(16);
      const color = vec4(0).toVar();
      let chain = If(which.equal(0), () => void color.assign(read(this.arrays[0])));
      for (let i = 1; i < this.arrays.length; i++) chain = chain.ElseIf(which.equal(i), () => void color.assign(read(this.arrays[i])));
      return color;
    })();
  }

  dispose(): void {
    for (const array of this.arrays) {
      destroyLater(array.texture);
      array.node.value.dispose();
    }
    this.arrays.length = 0;
  }

  private arrayFor(key: string, texture: Texture, format: GPUTextureFormat, width: number, height: number, levels: number): number {
    const found = this.arrays.findIndex((array) => array.key === key);
    if (found >= 0) return found;
    if (this.arrays.length >= this.maxArrays)
      throw new Error(
        `@drawcall/bindless: texture "${texture.name}" needs a texture array of its own (${key}), beyond the ${this.maxArrays} a shader may sample; ` +
          "give textures fewer distinct formats, sizes, mip levels and samplers, or lower `reserve`",
      );
    const gpu = this.arrayTexture(format, width, height, levels, FIRST_CAPACITY);
    const array: TextureArray = { key, format, width, height, levels, texture: gpu, node: textureNode(this.wrap(gpu, texture)), used: [] };
    this.arrays.push(array);
    return this.arrays.length - 1;
  }

  /** A free layer of `array`, which grows the array when it has none. */
  private layerIn(array: TextureArray): number {
    let layer = array.used.indexOf(false);
    if (layer < 0) {
      layer = array.used.length;
      const capacity = array.texture.depthOrArrayLayers;
      const max = this.device.limits.maxTextureArrayLayers;
      if (layer === max) throw new Error(`@drawcall/bindless: a texture array holds at most ${max} textures on this device (${array.key})`);
      if (layer === capacity) this.resize(array, Math.min(max, capacity * GROWTH));
    }
    array.used[layer] = true;
    return layer;
  }

  /** Move `array` to an array of `layers` layers, copying the layers both have. */
  private resize(array: TextureArray, layers: number): void {
    const old = array.texture;
    const resized = this.arrayTexture(array.format, array.width, array.height, array.levels, layers);
    const encoder = this.device.createCommandEncoder({ label: "@drawcall/bindless resize" });
    for (let level = 0; level < array.levels; level++)
      encoder.copyTextureToTexture(
        { texture: old, mipLevel: level },
        { texture: resized, mipLevel: level },
        extentOf(old, level, Math.min(layers, old.depthOrArrayLayers)),
      );
    this.device.queue.submit([encoder.finish()]);
    destroyLater(old);
    const wrapper = array.node.value;
    array.node.value = this.wrap(resized, wrapper);
    wrapper.dispose();
    array.texture = resized;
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
