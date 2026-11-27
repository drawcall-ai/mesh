import { CacheEntry, type Value } from "@drawcall/cache";
import { resolveAO, type AOOptions } from "@drawcall/ao/options";
import { deviceOf } from "@drawcall/bindless";
import { BLOCK_FORMATS, MergedMesh, blockFormatOf, type BlockFormat } from "@drawcall/merge";
import { Loader, type LoadingManager, type Object3D } from "three/webgpu";
import { decodeGeometry, decodeTextures, encodeGeometry, encodeTextures } from "./codec.ts";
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
 * in @drawcall/cache keyed by the source function and the AO options: its geometry once, and its textures once per GPU
 * block format. The cache plugin warms each literal `new CachedMeshLoader().loadAsync({ ... })` in Node, storing every
 * format, so browsers read the merged mesh in the format their GPU samples without running the source; a browser that
 * misses merges it for itself.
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
    const { session, storesEveryFormat } = this.platform;
    const drawn = await drawnFormat(this.platform);
    const formats = storesEveryFormat ? [...BLOCK_FORMATS] : [drawn];
    const geometryEntry = this.entry({ source, ao: options });
    // The AO map is one of the textures.
    const textureEntries = formats.map((format) => this.entry({ source, ao: options, format }));
    const [geometry, ...textures] = await Promise.all([geometryEntry, ...textureEntries].map((entry) => entry.load()));
    const at = formats.indexOf(drawn);
    const drawnTextures = textures[at];
    if (geometry && drawnTextures && textures.every((entry) => entry !== undefined))
      return new MergedMesh({ ...(await decodeGeometry(geometry)), ...(await decodeTextures(drawnTextures)) });
    const { build } = await import("@drawcall/merge/build");
    const merged = await session((renderer) =>
      scoped(deviceOf(renderer), async () => {
        const bakeAO = options && (await import("@drawcall/ao")).bakeAO;
        const object = await source({ manager: this.manager });
        return build(object, renderer, formats, bakeAO ? (batches) => bakeAO(batches, deviceOf(renderer), options) : undefined);
      }),
    );
    if (geometry === undefined) await geometryEntry.save(await encodeGeometry(merged[0]));
    for (const [i, entry] of textureEntries.entries()) if (textures[i] === undefined) await entry.save(await encodeTextures(merged[i]));
    return new MergedMesh(merged[at]);
  }

  /** The entry of what `dependencies` derive, by name. Bump the version when the build, the AO bake or a stored layout changes. */
  private entry(dependencies: Record<string, Value>): CacheEntry {
    return new CacheEntry({
      version: "@drawcall/mesh@2",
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
