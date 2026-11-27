import { ASTC4x4Encoder, BC4Encoder, BC7Encoder, padToBlockMultiple, type MipLevel } from "gputex";
import type { BlockFormat, TextureData, TextureImage } from "@drawcall/merge";

/** `images` as GPU blocks in `format` on `device`, as the loader gives a merged mesh them, by gputex on its own. */
export async function encodeAll(device: GPUDevice, images: readonly TextureImage[], format: BlockFormat): Promise<TextureData[]> {
  const encoders = format === "astc" ? [new ASTC4x4Encoder({ device })] : [new BC7Encoder({ device }), new BC4Encoder({ device })];
  try {
    const textures: TextureData[] = [];
    for (const { pixels, levels, opaque, ...image } of images) {
      const [first] = pixels;
      if (!(first instanceof Uint8Array)) throw new Error("a test image is not texels");
      const chain: MipLevel[] = [{ data: new Uint8ClampedArray(first), width: image.width, height: image.height }];
      while (chain.length < levels) chain.push(halve(chain[chain.length - 1], image.srgb));
      const encoder = encoders[format === "bc7" && image.channels === 1 ? 1 : 0];
      const { levels: encoded } = await encoder.encodeMipChainToBytes(chain.map(padToBlockMultiple), { opaque });
      textures.push({ ...image, levels: encoded.map(({ data }) => data) });
    }
    return textures;
  } finally {
    for (const encoder of encoders) encoder.destroy();
  }
}

/** The next mip level of `level`, each texel the mean of four, sRGB colour as linear light, as the loader averages. */
function halve({ data, width, height }: MipLevel, srgb: boolean): MipLevel {
  const linear = (v: number) => ((v /= 255) <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
  const encoded = (v: number) => 255 * (v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055);
  const [w, h] = [Math.max(1, width >> 1), Math.max(1, height >> 1)];
  const out = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      for (let k = 0; k < 4; k++) {
        const at = (dx: number, dy: number) => data[(Math.min(height - 1, 2 * y + dy) * width + Math.min(width - 1, 2 * x + dx)) * 4 + k];
        const four = [at(0, 0), at(1, 0), at(0, 1), at(1, 1)];
        out[(y * w + x) * 4 + k] = srgb && k < 3 ? encoded(four.reduce((sum, v) => sum + linear(v), 0) / 4) : four.reduce((sum, v) => sum + v, 0) / 4;
      }
  return { data: out, width: w, height: h };
}
