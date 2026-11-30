import type { Baked, BakedMaps } from "@drawcall/merge";
import { DataUtils } from "three/webgpu";
import type { DecodeFile, EncodeFile } from "./schema.ts";

// The image files of what a merged mesh baked, which hold floats in lossless 8-bit texels, as browsers decode them
// exactly.

/**
 * The baked maps' light and occlusion as a lossless image file, a texel's six bytes in two opaque pixels, as browsers
 * decode them exactly: `height` rows of the first three bytes of its RGB9E5 light, then as many of its last and its
 * occlusion's half float, low byte first, each 0 where it was not baked.
 */
export async function encodeMaps({ width, height, light, occlusion }: BakedMaps, encodeFile: EncodeFile): Promise<Uint8Array> {
  const count = width * height;
  const image = new Uint8Array(count * 8).fill(255);
  for (let t = 0; t < count; t++) {
    const [word, half] = [light?.[t] ?? 0, occlusion?.[t] ?? 0];
    image.set([word & 255, (word >>> 8) & 255, (word >>> 16) & 255], 4 * t);
    image.set([word >>> 24, half & 255, half >>> 8], 4 * (count + t));
  }
  return encodeFile(image, width, height * 2, "exact");
}

/** The light and occlusion of an image file `encodeMaps` wrote, those `baked`. */
export async function decodeMaps(file: Uint8Array, baked: Omit<Baked, "maps">, decodeFile: DecodeFile): Promise<Pick<BakedMaps, "light" | "occlusion">> {
  const image = pixelsOf(await decodeFile(file));
  const count = image.length / 8;
  const light = baked.light ? new Uint32Array(count) : null;
  const occlusion = baked.ao ? new Uint16Array(count) : null;
  for (let t = 0; t < count; t++) {
    const [a, b] = [4 * t, 4 * (count + t)];
    if (light) light[t] = (image[a] | (image[a + 1] << 8) | (image[a + 2] << 16) | (image[b] << 24)) >>> 0;
    if (occlusion) occlusion[t] = image[b + 1] | (image[b + 2] << 8);
  }
  return { light, occlusion };
}

/**
 * RGBA half floats, `width`×`height`, as a lossless image file of shared exponents, as Radiance's RGBE, alpha left
 * out: `height` rows of the red, green and blue mantissas, then as many of their exponent, a byte each, every texel
 * opaque, as browsers decode it exactly. A value is its mantissa / 255 times 2 to its exponent less 128.
 */
export async function encodeHalves(texels: Uint16Array, width: number, height: number, encodeFile: EncodeFile): Promise<Uint8Array> {
  const count = width * height;
  const image = new Uint8Array(count * 8).fill(255);
  for (let t = 0; t < count; t++) {
    const rgb = Array.from(texels.subarray(4 * t, 4 * t + 3), DataUtils.fromHalfFloat);
    const max = Math.max(...rgb);
    const exponent = max >= 2 ** -100 ? Math.floor(Math.log2(max)) + 1 : -128;
    image.set(
      rgb.map((value) => Math.min(255, Math.max(0, Math.round((value / 2 ** exponent) * 255)))),
      4 * t,
    );
    image.set([exponent + 128, 0, 0], 4 * (count + t));
  }
  return encodeFile(image, width, height * 2, "exact");
}

/** The half float of each exponent and mantissa `encodeHalves` writes, by exponent << 8 | mantissa, built when first read. */
let halves: Uint16Array | undefined;

/** The RGBA half floats of an image file `encodeHalves` wrote, alpha 1. */
export async function decodeHalves(file: Uint8Array, decodeFile: DecodeFile): Promise<Uint16Array<ArrayBuffer>> {
  const image = pixelsOf(await decodeFile(file));
  const count = image.length / 8;
  const one = DataUtils.toHalfFloat(1);
  halves ??= Uint16Array.from({ length: 1 << 16 }, (_, i) => DataUtils.toHalfFloat(Math.min(65504, ((i & 255) / 255) * 2 ** ((i >> 8) - 128))));
  const texels = new Uint16Array(count * 4);
  for (let t = 0; t < count; t++) {
    const exponent = image[4 * (count + t)] << 8;
    for (let k = 0; k < 3; k++) texels[4 * t + k] = halves[exponent | image[4 * t + k]];
    texels[4 * t + 3] = one;
  }
  return texels;
}

/** The RGBA8 texels of a decoded image file, read from a bitmap through a canvas, exact for an opaque one. */
function pixelsOf(image: Uint8Array | ImageBitmap): Uint8Array {
  if (image instanceof Uint8Array) return image;
  const context = new OffscreenCanvas(image.width, image.height).getContext("2d");
  if (!context) throw new Error("@drawcall/mesh: this browser cannot read an image's texels");
  context.drawImage(image, 0, 0);
  return new Uint8Array(context.getImageData(0, 0, image.width, image.height).data.buffer);
}
