import {
  ClampToEdgeWrapping,
  LinearFilter,
  MirroredRepeatWrapping,
  NearestFilter,
  NearestMipmapLinearFilter,
  NearestMipmapNearestFilter,
  LinearMipmapNearestFilter,
  type Renderer,
  type Texture,
  type Wrapping,
} from "three/webgpu";

// What both kinds of storage read from three: its device, the GPU texture it uploaded a texture to, and the sampler a
// texture asks for.

/** The device a WebGPURenderer draws with on WebGPU, which three's backend types leave out. */
export function deviceOf(renderer: Renderer): GPUDevice {
  const device: unknown = Reflect.get(renderer.backend, "device");
  if (!(typeof device === "object" && device !== null && "queue" in device))
    throw new Error("@drawcall/bindless: needs a WebGPURenderer initialised on WebGPU (await renderer.init()), not its WebGL fallback");
  return device as GPUDevice;
}

/** The GPU texture three holds `texture` in, uploaded first if it is not yet. */
export function gpuTextureOf(renderer: Renderer, texture: Texture): GPUTexture {
  if (texture.version === 0) throw new Error(`@drawcall/bindless: texture "${texture.name}" has no image yet; register it once it has loaded`);
  renderer.initTexture(texture);
  const uploaded = (renderer.backend as unknown as { get(texture: Texture): { texture?: GPUTexture } }).get(texture).texture;
  if (!uploaded) throw new Error(`@drawcall/bindless: three did not upload texture "${texture.name}"`);
  if (uploaded.dimension !== "2d" || uploaded.depthOrArrayLayers !== 1)
    throw new Error(`@drawcall/bindless: texture "${texture.name}" is not a single 2D image; only 2D textures can be registered`);
  return uploaded;
}

/** Block-compressed formats, which are copied as they are, since nothing renders to them. */
export const isCompressed = (format: GPUTextureFormat): boolean => /^(bc|etc2|eac|astc)/.test(format);

/** The sampler `texture` asks for, as a WebGPU descriptor. */
export function samplerOf(texture: Texture): GPUSamplerDescriptor {
  const nearestMin = texture.minFilter === NearestFilter || texture.minFilter === NearestMipmapNearestFilter || texture.minFilter === NearestMipmapLinearFilter;
  const nearestMip = texture.minFilter === NearestMipmapNearestFilter || texture.minFilter === LinearMipmapNearestFilter;
  const mipmapped = texture.minFilter !== NearestFilter && texture.minFilter !== LinearFilter;
  const descriptor: GPUSamplerDescriptor = {
    addressModeU: addressOf(texture.wrapS),
    addressModeV: addressOf(texture.wrapT),
    magFilter: texture.magFilter === NearestFilter ? "nearest" : "linear",
    minFilter: nearestMin ? "nearest" : "linear",
    mipmapFilter: nearestMip ? "nearest" : "linear",
    ...(mipmapped ? {} : { lodMaxClamp: 0 }),
  };
  // WebGPU filters anisotropically only when every filter is linear.
  const linear = descriptor.magFilter === "linear" && descriptor.minFilter === "linear" && descriptor.mipmapFilter === "linear";
  if (linear && texture.anisotropy > 1) descriptor.maxAnisotropy = Math.min(16, Math.floor(texture.anisotropy));
  return descriptor;
}

function addressOf(wrap: Wrapping): GPUAddressMode {
  if (wrap === ClampToEdgeWrapping) return "clamp-to-edge";
  if (wrap === MirroredRepeatWrapping) return "mirror-repeat";
  return "repeat";
}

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
  const block = isCompressed(format) ? (/^(bc1|bc4|etc2-rgb8|eac-r11)/.test(format) ? 8 : 16) : 0;
  const texel = /16float/.test(format) ? 8 : /32float/.test(format) ? 16 : 4;
  let bytes = 0;
  for (let level = 0; level < levels; level++) {
    const w = Math.max(1, width >> level),
      h = Math.max(1, height >> level);
    bytes += block ? Math.ceil(w / 4) * Math.ceil(h / 4) * block : w * h * texel;
  }
  return bytes;
}
