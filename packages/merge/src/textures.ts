import type { Texture } from "three/webgpu";
import type { MapData, SamplerData } from "./data.ts";

// What the table reads of a three texture: its uv transform, its sampler and whether it has mip levels.

/** `texture`'s uv transform, its matrix updated as three updates it to draw. */
export function transformOf(texture: Texture): MapData["transform"] {
  if (texture.matrixAutoUpdate) texture.updateMatrix();
  const e = texture.matrix.elements;
  return [e[0], e[3], e[6], e[1], e[4], e[7]];
}

export const samplerDataOf = ({ wrapS, wrapT, magFilter, minFilter, anisotropy }: Texture): SamplerData => ({ wrapS, wrapT, magFilter, minFilter, anisotropy });

/**
 * Whether three gives `texture` more than one mip level, which it samples whatever the filter: levels of its own, or
 * ones it generates for an uncompressed texture.
 */
export const mipmappedOf = (texture: Texture): boolean =>
  texture.mipmaps.length > 0 ? texture.mipmaps.length > 1 : texture.generateMipmaps && !("isCompressedTexture" in texture);
