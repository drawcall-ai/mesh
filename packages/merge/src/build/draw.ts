import { float, sqrt, sRGBTransferOETF, screenCoordinate, texture as sample, vec3, vec4 } from "three/tsl";
import { NodeMaterial, QuadMesh, RenderTarget, type Node, type Texture, type WebGPURenderer } from "three/webgpu";
import type { Recipe } from "./table.ts";

/**
 * The texels of `recipe` as RGBA8 bytes, `size`² in rows from v = 0: each source sampled where three samples it at the
 * texel's centre, through its own sampler, and stretched over the square. Constants are values as three samples them.
 */
export async function draw(renderer: WebGPURenderer, { size, srgb, channels }: Recipe): Promise<Uint8Array<ArrayBuffer>> {
  // Rows of a render target run from its top, which fragment coordinates count from, as v counts from a texture's first
  // row.
  const uv = screenCoordinate.xy.div(size);
  const reads = new Map<Texture, Node<"vec4">>();
  const read = (channel: Recipe["channels"][number]): Node<"float"> => {
    if (typeof channel === "number") return float(channel);
    let texel = reads.get(channel.texture);
    if (!texel) reads.set(channel.texture, (texel = sample(channel.texture, uv)));
    if (channel.component !== "z") return [texel.x, texel.y, texel.z, texel.w][channel.component];
    // Stored as a normal map stores its components, from [-1, 1] to [0, 1].
    const xy = texel.xy.mul(2).sub(1);
    return sqrt(xy.dot(xy).oneMinus().saturate()).mul(0.5).add(0.5);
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
    // A copy on a buffer of its own, as WebGPU uploads take it.
    return Uint8Array.from(new Uint8Array(pixels.buffer, pixels.byteOffset, pixels.byteLength));
  } finally {
    target.dispose();
    material.dispose();
  }
}
