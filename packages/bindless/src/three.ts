import { isCompressed } from "./formats.ts";
import {
  ClampToEdgeWrapping,
  LinearMipmapLinearFilter,
  MirroredRepeatWrapping,
  NearestFilter,
  NearestMipmapLinearFilter,
  NearestMipmapNearestFilter,
  type Renderer,
  type Texture,
  type Wrapping,
} from "three/webgpu";

// What resource tables and texture arrays read from three: its device, the GPU texture it uploaded a texture to, the
// shader stage it builds, the sampler a texture asks for, and when it submits a frame.

/** The device a WebGPURenderer draws with on WebGPU, which three's backend types leave out. */
export function deviceOf(renderer: Renderer): GPUDevice {
  const device: unknown = Reflect.get(renderer.backend, "device");
  if (!isDevice(device)) throw new Error("@drawcall/mesh: needs a WebGPURenderer initialised on WebGPU (await renderer.init()), not its WebGL fallback");
  return device;
}

/** The GPU texture three's backend holds `texture` in, which its types leave out. */
export function gpuTextureOf(renderer: Renderer, texture: Texture): GPUTexture {
  // three's backend keeps what it made for an object under the object.
  const data: unknown = Reflect.apply(Reflect.get(renderer.backend, "get"), renderer.backend, [texture]);
  const gpu: unknown = typeof data === "object" && data !== null ? Reflect.get(data, "texture") : undefined;
  if (!isTexture(gpu)) throw new Error(`@drawcall/mesh: three holds texture "${texture.name}" in no GPU texture`);
  return gpu;
}

/** The GPU texture three holds `texture` in, uploaded first if it is not yet: a 2D texture compressed in 4x4 blocks. */
export function compressedOf(renderer: Renderer, texture: Texture): GPUTexture {
  const name = `@drawcall/mesh: texture "${texture.name}"`;
  if (texture.version === 0) throw new Error(`${name} has no image of its own uploaded; register it once it has loaded`);
  renderer.initTexture(texture);
  const uploaded = gpuTextureOf(renderer, texture);
  if (uploaded.dimension !== "2d" || uploaded.depthOrArrayLayers !== 1) throw new Error(`${name} is not a single 2D image`);
  if (!isCompressed(uploaded.format)) throw new Error(`${name} is ${uploaded.format}; registered textures are compressed in 4x4 blocks`);
  return uploaded;
}

const isDevice = (value: unknown): value is GPUDevice => typeof value === "object" && value !== null && "queue" in value && "createTexture" in value;
const isTexture = (value: unknown): value is GPUTexture => typeof value === "object" && value !== null && "createView" in value && "format" in value;

/** Throw unless `builder`, three's node builder, builds a fragment shader, the only one handles are sampled in. */
export function requireFragment(builder: unknown): void {
  // three's builder types leave the stage out.
  if (Reflect.get(Object(builder), "shaderStage") !== "fragment") throw new Error("@drawcall/mesh: textures are sampled by handle in fragment shaders only");
}

/** A WebGPU sampler descriptor with its filters and address modes set. */
export type Sampler = GPUSamplerDescriptor & Required<Pick<GPUSamplerDescriptor, "addressModeU" | "addressModeV" | "magFilter" | "minFilter" | "mipmapFilter">>;

/**
 * The sampler `texture` asks for, as a WebGPU descriptor made as three makes it: a filter without mipmaps reads the
 * nearest mip level the texture has, and only the textures three gives levels have more than one.
 */
export function samplerOf(texture: Texture): Sampler {
  const nearest = (filter: number) => filter === NearestFilter || filter === NearestMipmapNearestFilter || filter === NearestMipmapLinearFilter;
  const linearMip = texture.minFilter === NearestMipmapLinearFilter || texture.minFilter === LinearMipmapLinearFilter;
  const descriptor: Sampler = {
    addressModeU: addressOf(texture.wrapS),
    addressModeV: addressOf(texture.wrapT),
    magFilter: nearest(texture.magFilter) ? "nearest" : "linear",
    minFilter: nearest(texture.minFilter) ? "nearest" : "linear",
    mipmapFilter: linearMip ? "linear" : "nearest",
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

/**
 * Destroy `texture` once the frame being encoded has been submitted: three encodes a whole render into one command
 * buffer, which may already bind it, and submits that at the end of the render.
 */
export function destroyLater(texture: GPUTexture): void {
  setTimeout(() => texture.destroy());
}
