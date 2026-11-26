import { CacheEntry } from "@drawcall/cache";
import { drawnFormat, session, storedFormats } from "#platform";
import { Mesh, Texture, type Object3D } from "three/webgpu";
import { decode, encode } from "./codec.js";
import type { BlockFormat } from "./merged.js";
import { MergedMesh } from "./mesh.js";

export interface MergedMeshRequest {
  /**
   * Creates the static scene to merge, its textures loaded. Write it inline in the load: the cache plugin warms it from
   * its source in Node, so it may use only globals, its own declarations and what it imports dynamically. The merge
   * disposes the geometries, materials and textures of what it returns, so return objects nothing else draws.
   */
  source: () => Object3D | Promise<Object3D>;
}

export interface CachedMergedMeshLoaderOptions {
  /** The URL browsers read merged meshes from, including any Vite base, such as `/app/_cache/`. Defaults to `/_cache/`. */
  basePath?: string;
}

/**
 * Merges a static scene into as few draws as its materials allow, stored in @drawcall/cache keyed by the source
 * function, once per GPU block format of its textures. The cache plugin warms each literal
 * `new CachedMergedMeshLoader().loadAsync({ ... })` in Node, storing every format, so browsers read the merged mesh
 * in the format their GPU samples without running the source; a browser that misses merges it for itself.
 */
export class CachedMergedMeshLoader {
  constructor(private readonly options: CachedMergedMeshLoaderOptions = {}) {}

  /** The merged mesh. It draws with WebGPURenderer on WebGPU only. */
  async loadAsync({ source }: MergedMeshRequest): Promise<MergedMesh> {
    const [formats, drawn] = await Promise.all([storedFormats(), drawnFormat()]);
    const entries = formats.map((format) => this.entryOf(source, format));
    const stored = await Promise.all(entries.map((entry) => entry.load()));
    const at = formats.indexOf(drawn);
    const bytes = stored[at];
    if (bytes && stored.every((entry) => entry)) return new MergedMesh(await decode(bytes));
    const { build } = await import("./build/index.js");
    const built = await session(async (renderer) => {
      const object = await source();
      try {
        return await build(object, renderer, formats);
      } finally {
        free(object);
      }
    });
    for (const [i, entry] of entries.entries()) if (stored[i] === undefined) await entry.save(await encode(built[i]));
    return new MergedMesh(built[at]);
  }

  private entryOf(source: MergedMeshRequest["source"], format: BlockFormat): CacheEntry {
    // Bump the version when the build or the stored layout changes.
    return new CacheEntry({
      version: "@drawcall/mesh/merge@1",
      basePath: this.options.basePath,
      dependencies: { source: { value: source }, format: { value: format } },
    });
  }
}

/** Free what the source made, which the merged mesh holds none of. */
function free(object: Object3D): void {
  object.traverse((node) => {
    if (!(node instanceof Mesh)) return;
    node.geometry.dispose();
    for (const material of [node.material].flat()) {
      for (const value of Object.values(material)) if (value instanceof Texture) value.dispose();
      material.dispose();
    }
  });
}
