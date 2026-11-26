// The GPU texture formats registered textures come in, and their sizes.

/** Uncompressed formats these filter, blit and render to on every device, and the bytes of their texels. */
const TEXEL_BYTES = new Map<GPUTextureFormat, number>([
  ["r8unorm", 1],
  ["rg8unorm", 2],
  ["rgba8unorm", 4],
  ["rgba8unorm-srgb", 4],
  ["bgra8unorm", 4],
  ["bgra8unorm-srgb", 4],
  ["r16float", 2],
  ["rg16float", 4],
  ["rgba16float", 8],
]);

/** Block-compressed formats of 4x4 blocks, which are copied as they are, since nothing renders to them. */
export const isCompressed = (format: GPUTextureFormat): boolean => /^(bc[1-7]h?-|etc2-|eac-|astc-4x4-)/.test(format);

/** The size of `level` of `texture` as copies take it: whole blocks of a compressed format. */
export function extentOf(texture: GPUTexture, level: number, depthOrArrayLayers = 1): GPUExtent3DDict {
  const side = (full: number) => {
    const size = Math.max(1, full >> level);
    return isCompressed(texture.format) ? Math.ceil(size / 4) * 4 : size;
  };
  return { width: side(texture.width), height: side(texture.height), depthOrArrayLayers };
}

/** The full mip chain of a `size`² texture. */
export const mipLevels = (size: number): number => Math.floor(Math.log2(size)) + 1;

/** Bytes of one array layer or texture of `format`, `width`×`height`, with `levels` mip levels. */
export function bytesOf(format: GPUTextureFormat, width: number, height: number, levels: number): number {
  let bytes = 0;
  for (let level = 0; level < levels; level++) {
    const w = Math.max(1, width >> level),
      h = Math.max(1, height >> level);
    bytes += isCompressed(format) ? Math.ceil(w / 4) * Math.ceil(h / 4) * blockBytes(format) : w * h * texelBytes(format);
  }
  return bytes;
}

const blockBytes = (format: GPUTextureFormat): number => (/^(bc1|bc4|etc2-rgb8|eac-r11)/.test(format) ? 8 : 16);

function texelBytes(format: GPUTextureFormat): number {
  const bytes = TEXEL_BYTES.get(format);
  if (bytes === undefined) throw new Error(`@drawcall/bindless: no texel size for ${format}`);
  return bytes;
}

/** Whether `format` is an uncompressed format these sample, blit and render to on every device. */
export const isBlittable = (format: GPUTextureFormat): boolean => TEXEL_BYTES.has(format);
