// The GPU texture formats registered textures come in, compressed in 4x4 blocks, and their sizes.

/** Block-compressed formats of 4x4 blocks: BC, ETC2, EAC and ASTC 4x4. */
export const isCompressed = (format: GPUTextureFormat): boolean => /^(bc[1-7]h?-|etc2-|eac-|astc-4x4-)/.test(format);

/** The size of `level` of `texture` as copies take it: whole blocks. */
export function extentOf(texture: GPUTexture, level: number, depthOrArrayLayers = 1): GPUExtent3DDict {
  const side = (full: number) => Math.ceil(Math.max(1, full >> level) / 4) * 4;
  return { width: side(texture.width), height: side(texture.height), depthOrArrayLayers };
}

/** Bytes of one array layer or texture of `format`, `width`×`height`, with `levels` mip levels. */
export function bytesOf(format: GPUTextureFormat, width: number, height: number, levels: number): number {
  const block = /^(bc1|bc4|etc2-rgb8|eac-r11)/.test(format) ? 8 : 16;
  let bytes = 0;
  for (let level = 0; level < levels; level++) bytes += Math.ceil(Math.max(1, width >> level) / 4) * Math.ceil(Math.max(1, height >> level) / 4) * block;
  return bytes;
}
