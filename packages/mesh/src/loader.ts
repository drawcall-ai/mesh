import { CacheEntry } from "@drawcall/cache";
import type { AOOptions } from "@drawcall/ao";
import { deviceOf } from "@drawcall/bindless";
import { MergedMesh, type BlockFormat } from "@drawcall/merge";
import { drawnFormat, session, storedFormats } from "#platform";
import type { Object3D } from "three/webgpu";
import { decode, encode } from "./codec.ts";

export interface MeshRequest {
  /**
   * Creates the static scene to merge, its textures loaded. Write it inline in the load: the cache plugin warms it from
   * its source in Node, so it may use only globals, its own declarations and what it imports dynamically.
   */
  source: () => Object3D | Promise<Object3D>;
  /**
   * Bake ambient occlusion per vertex into the merged mesh, which its materials apply to indirect light: `true`, or
   * options. Refines the merged geometry where AO varies; materials kept as they are, and transparent ones, receive none.
   */
  ao?: boolean | AOOptions;
}

export interface CachedMeshLoaderOptions {
  /** The URL browsers read merged meshes from, including any Vite base, such as `/app/_cache/`. Defaults to `/_cache/`. */
  basePath?: string;
}

/**
 * Merges a static scene into as few draws as its materials allow, optionally with ambient occlusion per vertex, stored
 * in @drawcall/cache keyed by the source function and the AO options, once per GPU block format of its textures. The
 * cache plugin warms each literal `new CachedMeshLoader().loadAsync({ ... })` in Node, storing every format, so browsers
 * read the merged mesh in the format their GPU samples without running the source; a browser that misses merges it for
 * itself.
 */
export class CachedMeshLoader {
  constructor(private readonly options: CachedMeshLoaderOptions = {}) {}

  /** The merged mesh. It draws with WebGPURenderer on WebGPU only. */
  async loadAsync({ source, ao = false }: MeshRequest): Promise<MergedMesh> {
    const options = ao === true ? {} : ao || null;
    const [formats, drawn] = await Promise.all([storedFormats(), drawnFormat()]);
    const entries = formats.map((format) => this.entryOf(source, options, format));
    const stored = await Promise.all(entries.map((entry) => entry.load()));
    const at = formats.indexOf(drawn);
    const bytes = stored[at];
    if (bytes && stored.every((entry) => entry !== undefined)) return new MergedMesh(await decode(bytes));
    const { build } = await import("@drawcall/merge/build");
    const merged = await session(async (renderer) => {
      const built = await build(await source(), renderer, formats);
      if (!options) return built;
      // AO reads geometry alone, which every format shares.
      const { bakeAO } = await import("@drawcall/ao");
      const batches = await bakeAO(built[0].batches, deviceOf(renderer), options);
      return built.map((data) => ({ ...data, batches }));
    });
    for (const [i, entry] of entries.entries()) if (stored[i] === undefined) await entry.save(await encode(merged[i]));
    return new MergedMesh(merged[at]);
  }

  private entryOf(source: MeshRequest["source"], ao: AOOptions | null, format: BlockFormat): CacheEntry {
    // Bump the version when the build, the AO bake or the stored layout changes.
    return new CacheEntry({
      version: "@drawcall/mesh@1",
      basePath: this.options.basePath,
      dependencies: { source: { value: source }, ao: { value: ao && { radius: ao.radius ?? null } }, format: { value: format } },
    });
  }
}
