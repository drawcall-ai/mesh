import type { Encoder, MipLevel } from "gputex";
import type { BlockFormat } from "../merged.js";

// Table textures as GPU blocks, encoded by gputex's compute shaders on the device that baked them. BC7 and ASTC 4x4
// both take a byte per texel, a quarter of RGBA8.

/** gputex's encoders per device, one per format, each made and compiled at its first encode. */
const encoders = new WeakMap<GPUDevice, Map<BlockFormat, Promise<Encoder>>>();

/** The blocks of every mip level of a `size`² RGBA8 image in `format`. */
export async function encodeBlocks(device: GPUDevice, format: BlockFormat, pixels: Uint8Array, size: number, srgb: boolean): Promise<Uint8Array[]> {
  const { padToBlockMultiple } = await import("gputex");
  const levels = mipChain(pixels, size, srgb);
  let opaque = true;
  for (let i = 3; i < pixels.length && opaque; i += 4) opaque = pixels[i] === 255;
  const { levels: encoded } = await (await encoderOf(device, format)).encodeMipChainToBytes(levels.map(padToBlockMultiple), { opaque });
  return encoded.map(({ data }) => data);
}

function encoderOf(device: GPUDevice, format: BlockFormat): Promise<Encoder> {
  let made = encoders.get(device);
  if (!made) encoders.set(device, (made = new Map()));
  let encoder = made.get(format);
  if (!encoder) {
    encoder = import("gputex").then(({ BC7Encoder, ASTC4x4Encoder }) => (format === "bc7" ? new BC7Encoder({ device }) : new ASTC4x4Encoder({ device })));
    made.set(format, encoder);
  }
  return encoder;
}

/**
 * Every mip level of a `size`² RGBA8 image, each texel the mean of four above it; sRGB colour is averaged as linear
 * light, as GPUs filter it.
 */
export function mipChain(pixels: Uint8Array, size: number, srgb: boolean): MipLevel[] {
  const levels: MipLevel[] = [{ data: new Uint8ClampedArray(pixels.buffer, pixels.byteOffset, pixels.byteLength), width: size, height: size }];
  for (let side = size >> 1; side >= 1; side >>= 1) {
    const above = levels[levels.length - 1].data,
      row = side * 8;
    const data = new Uint8ClampedArray(side * side * 4);
    for (let y = 0, out = 0; y < side; y++)
      for (let x = 0; x < side; x++, out += 4) {
        const a = y * 2 * row + x * 8,
          b = a + 4,
          c = a + row,
          d = c + 4;
        for (let k = 0; k < 4; k++)
          data[out + k] =
            srgb && k < 3
              ? TO_SRGB[Math.round((TO_LINEAR[above[a + k]] + TO_LINEAR[above[b + k]] + TO_LINEAR[above[c + k]] + TO_LINEAR[above[d + k]]) * (STEPS / 4))]
              : (above[a + k] + above[b + k] + above[c + k] + above[d + k] + 2) >> 2;
      }
    levels.push({ data, width: side, height: side });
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
