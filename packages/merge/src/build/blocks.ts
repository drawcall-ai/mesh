import { ASTC4x4Encoder, BC4Encoder, BC7Encoder, padToBlockMultiple, type Encoder, type MipLevel } from "gputex";
import { deviceOf } from "@drawcall/bindless";
import type { WebGPURenderer } from "three/webgpu";
import type { BlockFormat } from "../data.ts";

// Table textures as GPU blocks, encoded by gputex's compute shaders on the device that baked them. BC7 and ASTC 4x4
// both take a byte per texel, a quarter of RGBA8; BC4, for one channel, half a byte.

/** gputex's encoders on one renderer's device, one per block format, made at their first encode, until `destroy`. */
export class BlockEncoder {
  private readonly device: GPUDevice;
  private readonly encoders = new Map<"bc7" | "bc4" | "astc", Encoder>();

  constructor(renderer: WebGPURenderer) {
    this.device = deviceOf(renderer);
  }

  /** The blocks of every level of a mip chain of `channels` in the table's `format`, as `TextureData` describes it. */
  async encode(format: BlockFormat, chain: MipLevel[], channels: 1 | 4): Promise<Uint8Array[]> {
    const kind = format === "astc" ? "astc" : channels === 1 ? "bc4" : "bc7";
    let encoder = this.encoders.get(kind);
    if (!encoder) {
      const device = this.device;
      encoder = kind === "bc7" ? new BC7Encoder({ device }) : kind === "bc4" ? new BC4Encoder({ device }) : new ASTC4x4Encoder({ device });
      this.encoders.set(kind, encoder);
    }
    const texels = chain[0].data;
    let opaque = true;
    for (let i = 3; i < texels.length && opaque; i += 4) opaque = texels[i] === 255;
    const { levels } = await encoder.encodeMipChainToBytes(chain.map(padToBlockMultiple), { opaque });
    return levels.map(({ data }) => data);
  }

  destroy(): void {
    for (const encoder of this.encoders.values()) encoder.destroy();
    this.encoders.clear();
  }
}

/**
 * The mip levels of a `width`×`height` RGBA8 image: the image alone, or with `mipmapped` every level down to 1×1, each
 * texel the mean of the up to four above it; sRGB colour is averaged as linear light, as GPUs filter it.
 */
export function mipChain(pixels: Uint8Array, width: number, height: number, srgb: boolean, mipmapped: boolean): MipLevel[] {
  const levels: MipLevel[] = [{ data: new Uint8ClampedArray(pixels.buffer, pixels.byteOffset, pixels.byteLength), width, height }];
  while (mipmapped && Math.max(levels[levels.length - 1].width, levels[levels.length - 1].height) > 1) {
    const above = levels[levels.length - 1];
    const [w, h] = [Math.max(1, above.width >> 1), Math.max(1, above.height >> 1)];
    const data = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const [x0, x1] = [2 * x, Math.min(above.width - 1, 2 * x + 1)],
          [y0, y1] = [2 * y, Math.min(above.height - 1, 2 * y + 1)];
        const a = (y0 * above.width + x0) * 4,
          b = (y0 * above.width + x1) * 4,
          c = (y1 * above.width + x0) * 4,
          d = (y1 * above.width + x1) * 4;
        const out = (y * w + x) * 4;
        for (let k = 0; k < 4; k++) {
          const t = above.data;
          data[out + k] =
            srgb && k < 3
              ? TO_SRGB[Math.round((TO_LINEAR[t[a + k]] + TO_LINEAR[t[b + k]] + TO_LINEAR[t[c + k]] + TO_LINEAR[t[d + k]]) * (STEPS / 4))]
              : (t[a + k] + t[b + k] + t[c + k] + t[d + k] + 2) >> 2;
        }
      }
    levels.push({ data, width: w, height: h });
  }
  return levels;
}

/** Steps of linear light between 0 and 1 that `TO_SRGB` resolves, fine enough to give every sRGB byte. */
const STEPS = 1 << 14;
const TO_LINEAR = Float32Array.from({ length: 256 }, (_, v) => {
  const c = v / 255;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
});
const TO_SRGB = Uint8Array.from({ length: STEPS + 1 }, (_, i) => {
  const linear = i / STEPS;
  return Math.round((linear <= 0.0031308 ? linear * 12.92 : 1.055 * linear ** (1 / 2.4) - 0.055) * 255);
});
