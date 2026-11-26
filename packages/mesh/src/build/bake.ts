import { float, sRGBTransferOETF, screenCoordinate, texture as sample, vec3, vec4 } from "three/tsl";
import { NodeMaterial, QuadMesh, RenderTarget, type Node, type Texture, type WebGPURenderer } from "three/webgpu";
import type { Recipe } from "./materials.js";

/**
 * The texels of `recipe` as RGBA8 bytes, `size`² in rows from v = 0: each source sampled where three samples it at the
 * texel's centre, through its own sampler, and stretched over the square. Constants are bytes over 255.
 */
export async function bake(renderer: WebGPURenderer, { size, srgb, channels }: Recipe): Promise<Uint8Array> {
  const constants = channels.filter((channel) => typeof channel === "number");
  if (constants.length === channels.length) {
    const texel = constants.map((value) => Math.round(value * 255));
    const pixels = new Uint8Array(size * size * 4);
    for (let i = 0; i < pixels.length; i += 4) pixels.set(texel, i);
    return pixels;
  }
  // Rows of a render target run from its top, which fragment coordinates count from, as v counts from a texture's first row.
  const uv = screenCoordinate.xy.div(size);
  const reads = new Map<Texture, Node<"vec4">>();
  const read = (channel: Recipe["channels"][number]): Node<"float"> => {
    if (typeof channel === "number") return float(channel);
    let texel = reads.get(channel.texture);
    if (!texel) reads.set(channel.texture, (texel = sample(channel.texture, uv)));
    return [texel.x, texel.y, texel.z, texel.w][channel.component];
  };
  const [r, g, b, a] = channels.map(read);
  // three samples colour as linear values; colour textures store them sRGB-encoded. @types/three leaves the transfer
  // function's result untyped.
  const rgb = (srgb ? sRGBTransferOETF(vec3(r, g, b)) : vec3(r, g, b)) as Node<"vec3">;
  const material = new NodeMaterial();
  material.fragmentNode = vec4(rgb, a);
  const target = new RenderTarget(size, size, { depthBuffer: false });
  try {
    renderer.setRenderTarget(target);
    new QuadMesh(material).render(renderer);
    renderer.setRenderTarget(null);
    const pixels = await renderer.readRenderTargetPixelsAsync(target, 0, 0, size, size);
    return new Uint8Array(pixels.buffer, pixels.byteOffset, pixels.byteLength);
  } finally {
    target.dispose();
    material.dispose();
  }
}
