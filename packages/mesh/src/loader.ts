import { CacheEntry, type Value } from "@drawcall/cache";
import { resolveAO, type AOOptions } from "@drawcall/ao/options";
import { deviceOf } from "@drawcall/bindless";
import { MergedMesh, blockFormatOf, type BlockFormat } from "@drawcall/merge";
import { Loader, type LoadingManager, type Object3D } from "three/webgpu";
import { decodeGeometry, decodeImages, encodeGeometry, encodeImages } from "./codec.ts";
import { browser } from "./platform/browser.ts";
import type { Platform } from "./platform/platform.ts";

export interface MeshRequest {
  /**
   * Creates the static scene to merge, its textures loaded, such as through the loader's manager. Write it inline in
   * the load: the cache plugin warms it from its source in Node, so it may use only globals, its own declarations and
   * what it imports dynamically.
   */
  source: (context: { manager: LoadingManager }) => Object3D | Promise<Object3D>;
  /**
   * Bake ambient occlusion into an AO map over the merged mesh, which its materials apply to indirect light: `true`, or
   * options. Materials kept as they are, and transparent ones, receive none.
   */
  ao?: boolean | AOOptions;
}

export interface CachedMeshLoaderOptions {
  /** The URL browsers read merged meshes from, including any Vite base, such as `/app/_cache/`. Defaults to `/_cache/`. */
  basePath?: string;
}

/**
 * Merges a static scene into as few draws as its materials allow, optionally with baked ambient occlusion, stored
 * in @drawcall/cache keyed by the source function and the AO options: its geometry, and its textures as image files,
 * which each page block-compresses on its GPU, BC7 or ASTC 4x4. The cache plugin warms each literal
 * `new CachedMeshLoader().loadAsync({ ... })` in Node, so browsers read the merged mesh without running the source; a
 * browser that misses merges it for itself.
 */
export class CachedMeshLoader extends Loader<MergedMesh, MeshRequest> {
  /** Where the loader runs. */
  protected readonly platform: Platform = browser;

  constructor(
    manager?: LoadingManager,
    private readonly options: CachedMeshLoaderOptions = {},
  ) {
    super(manager);
  }

  /** Load as `loadAsync` does, calling back. */
  override load(request: MeshRequest, onLoad: (mesh: MergedMesh) => void, _onProgress?: unknown, onError?: (error: unknown) => void): void {
    this.loadAsync(request).then(onLoad, (error: unknown) => {
      if (!onError) throw error;
      onError(error);
    });
  }

  /** The merged mesh. It draws with WebGPURenderer on WebGPU only. */
  override async loadAsync({ source, ao = false }: MeshRequest): Promise<MergedMesh> {
    const options = ao === false ? null : resolveAO(ao === true ? {} : ao);
    const { session, encodeImage, decodeImage } = this.platform;
    const format = await drawnFormat(this.platform);
    const geometryEntry = this.entry({ source, ao: options, part: "geometry" });
    const imagesEntry = this.entry({ source, ao: options, part: "images" });
    const [geometry, images] = await Promise.all([geometryEntry.load(), imagesEntry.load()]);
    const { build, encode } = await import("@drawcall/merge/build");
    // Either way the textures are block-compressed for this GPU.
    const baked =
      geometry && images
        ? { ...(await decodeGeometry(geometry)), images: await decodeImages(images, decodeImage) }
        : await session((renderer) =>
            scoped(deviceOf(renderer), async () => {
              const object = await source({ manager: this.manager });
              if (!options) return build(object, renderer);
              const { bakeAO } = await import("@drawcall/ao");
              return build(object, renderer, (batches) => bakeAO(batches, deviceOf(renderer), options));
            }),
          );
    const textures = await session((renderer) => scoped(deviceOf(renderer), () => encode(renderer, baked.images, format)));
    if (!geometry || !images) {
      await geometryEntry.save(await encodeGeometry(baked));
      await imagesEntry.save(await encodeImages(baked.images, encodeImage));
    }
    return new MergedMesh({ ...baked, format, textures });
  }

  /** The entry of what `dependencies` derive, by name. Bump the version when the build, the AO bake or a stored layout changes. */
  private entry(dependencies: Record<string, Value>): CacheEntry {
    return new CacheEntry({
      version: "@drawcall/mesh@3",
      basePath: this.options.basePath,
      dependencies: Object.fromEntries(Object.entries(dependencies).map(([name, value]) => [name, { value }])),
    });
  }
}

/**
 * `work` on `device`, failing with the first GPU error it caused, which WebGPU otherwise only logs, so that nothing
 * broken is stored. A GPU error wins over `work`'s own, which may follow from it.
 */
async function scoped<T>(device: GPUDevice, work: () => Promise<T>): Promise<T> {
  device.pushErrorScope("out-of-memory");
  device.pushErrorScope("validation");
  const done = work();
  await done.catch(() => {});
  await device.queue.onSubmittedWorkDone();
  const invalid = await device.popErrorScope();
  const outOfMemory = await device.popErrorScope();
  const failure = invalid ?? outOfMemory;
  if (failure) throw new Error(`@drawcall/mesh: the GPU failed while merging: ${failure.message}`);
  return done;
}

const drawn = new Map<Platform, Promise<BlockFormat>>();

/** The block format `platform`'s adapter samples. */
function drawnFormat(platform: Platform): Promise<BlockFormat> {
  let format = drawn.get(platform);
  if (!format) {
    drawn.set(platform, (format = platform.adapter().then(({ features }) => blockFormatOf(features))));
    // A failed lookup, such as while the GPU process restarts, is tried again by the next load.
    format.catch(() => drawn.delete(platform));
  }
  return format;
}
