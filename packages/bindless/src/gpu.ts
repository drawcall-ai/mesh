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
  if (!isDevice(device)) throw new Error("@drawcall/bindless: needs a WebGPURenderer initialised on WebGPU (await renderer.init()), not its WebGL fallback");
  return device;
}

/** The GPU texture three holds `texture` in, uploaded first if it is not yet: a 2D texture of a format these sample. */
export function gpuTextureOf(renderer: Renderer, texture: Texture): GPUTexture {
  const name = `@drawcall/bindless: texture "${texture.name}"`;
  if (texture.version === 0) throw new Error(`${name} has no image yet; register it once it has loaded`);
  renderer.initTexture(texture);
  // three's backend keeps what it made for an object under the object; its types leave `get` out.
  const data: unknown = Reflect.apply(Reflect.get(renderer.backend, "get"), renderer.backend, [texture]);
  const uploaded: unknown = typeof data === "object" && data !== null ? Reflect.get(data, "texture") : undefined;
  if (!isTexture(uploaded)) throw new Error(`${name} was not uploaded by three`);
  if (uploaded.dimension !== "2d" || uploaded.depthOrArrayLayers !== 1) throw new Error(`${name} is not a single 2D image`);
  if (!(isCompressed(uploaded.format) || FILTERABLE.has(uploaded.format)))
    throw new Error(`${name} is ${uploaded.format}; registered textures are filterable 8-bit or 16-bit float colour, or compressed in 4x4 blocks`);
  return uploaded;
}

const isDevice = (value: unknown): value is GPUDevice => typeof value === "object" && value !== null && "queue" in value && "createTexture" in value;
const isTexture = (value: unknown): value is GPUTexture => typeof value === "object" && value !== null && "createView" in value && "format" in value;

/** Uncompressed formats these filter, blit and render to on every device. */
const FILTERABLE = new Set<GPUTextureFormat>([
  "r8unorm",
  "rg8unorm",
  "rgba8unorm",
  "rgba8unorm-srgb",
  "bgra8unorm",
  "bgra8unorm-srgb",
  "r16float",
  "rg16float",
  "rgba16float",
]);

const TEXEL_BYTES = new Map<GPUTextureFormat, number>([
  ["r8unorm", 1],
  ["rg8unorm", 2],
  ["r16float", 2],
  ["rg16float", 4],
  ["rgba16float", 8],
]);

/** Throw unless `builder`, three's node builder, builds a fragment shader, the only one handles are sampled in. */
export function inFragment(builder: unknown): void {
  // three's builder types leave the stage out.
  if (Reflect.get(Object(builder), "shaderStage") !== "fragment")
    throw new Error("@drawcall/bindless: textures are sampled by handle in fragment shaders only");
}

/** Block-compressed formats of 4x4 blocks, which are copied as they are, since nothing renders to them. */
export const isCompressed = (format: GPUTextureFormat): boolean => /^(bc[1-7]-|etc2-|eac-|astc-4x4-)/.test(format);

/** A WebGPU sampler descriptor with its filters and address modes set. */
export type Sampler = GPUSamplerDescriptor & Required<Pick<GPUSamplerDescriptor, "addressModeU" | "addressModeV" | "magFilter" | "minFilter" | "mipmapFilter">>;

/** The sampler `texture` asks for, as a WebGPU descriptor. */
export function samplerOf(texture: Texture): Sampler {
  const nearestMin = texture.minFilter === NearestFilter || texture.minFilter === NearestMipmapNearestFilter || texture.minFilter === NearestMipmapLinearFilter;
  const nearestMip = texture.minFilter === NearestMipmapNearestFilter || texture.minFilter === LinearMipmapNearestFilter;
  const mipmapped = texture.minFilter !== NearestFilter && texture.minFilter !== LinearFilter;
  const descriptor: Sampler = {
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
  const block = isCompressed(format) ? (/^(bc1|bc4|etc2-rgb8|eac-r11-)/.test(format) ? 8 : 16) : 0;
  const texel = TEXEL_BYTES.get(format) ?? 4;
  let bytes = 0;
  for (let level = 0; level < levels; level++) {
    const w = Math.max(1, width >> level),
      h = Math.max(1, height >> level);
    bytes += block ? Math.ceil(w / 4) * Math.ceil(h / 4) * block : w * h * texel;
  }
  return bytes;
}

/**
 * Destroy `texture` once the frame being encoded has been submitted: three encodes a whole render into one command
 * buffer, which may already bind it, and submits that at the end of the render.
 */
export function destroyLater(texture: GPUTexture): void {
  setTimeout(() => texture.destroy());
}
