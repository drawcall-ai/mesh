import type { Node, Texture } from "three/webgpu";

/** Where registered textures live: texture arrays, or a WebGPU resource table. */
export interface Storage {
  readonly tables: boolean;
  readonly byteLength: number;
  register(texture: Texture): number;
  release(handle: number): void;
  sample(handle: Node<"uint">, uv: Node<"vec2">): Node<"vec4">;
  dispose(): void;
}
