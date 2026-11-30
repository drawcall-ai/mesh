import type { Baked, BakedMaps } from "@drawcall/merge";
import { DataUtils } from "three/webgpu";
import type { DecodeFile } from "./schema.ts";

// The floats of what a merged mesh baked from the lossless image files `writeMerged` stores them in, as browsers decode
// them exactly.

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
