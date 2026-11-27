import { CacheEntry, type Value } from "@drawcall/cache";
import type { AOOptions, Baking } from "@drawcall/bake/options";
import { deviceOf } from "@drawcall/bindless";
import { MergedMesh, type ReflectionData } from "@drawcall/merge";
import { BlockEncoder } from "./blocks.ts";
import { Loader, type LoadingManager, type Object3D } from "three/webgpu";
import { decodeGeometry, decodeImage, decodeTextures, encodeGeometry, encodeImage, encodeTextures, fillOf } from "./codec.ts";
import { resolveOptions, type InteriorOptions } from "./options.ts";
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
   * Bake ambient occlusion over the merged mesh, into an AO map and its vertices, which its materials apply to indirect
   * light: `true`, or options. Materials kept as they are, and transparent ones, receive none.
   */
  ao?: boolean | AOOptions;
  /**
   * The source is the inside of a building, loaded apart from its outside: its AO is the share of view out through its
   * openings, which shades the light from outside, its lamps bake into a lightmap, and it reflects its own room. `true`,
   * or options. Its AO is baked whatever `ao` says, which takes its density alone.
   */
  interior?: boolean | InteriorOptions;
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
  override async loadAsync({ source, ao, interior }: MeshRequest): Promise<MergedMesh> {
    const { baking, reflections } = resolveOptions(ao, interior);
    // The device that compresses the textures, and its pipelines, get ready while the entries download.
    const device = encodingDevice(this.platform);
    const encoder = device.then((gpu) => BlockEncoder.on(gpu));
    try {
      return await this.loadMerged(source, baking, reflections, device, encoder);
    } finally {
      await encoder.then(
        (blocks) => blocks.destroy(),
        () => {},
      );
    }
  }

  /** The merged mesh as the cache holds it, or merged, stored, then compressed by `encoder` on `device`. */
  private async loadMerged(
    source: MeshRequest["source"],
    baking: Baking | null,
    reflections: ReflectionData | null,
    device: Promise<GPUDevice>,
    encoder: Promise<BlockEncoder>,
  ): Promise<MergedMesh> {
    const { session, encodeFile, decodeFile } = this.platform;
    const geometryEntry = this.entry({ source, baking, part: "geometry" });
    const texturesEntry = this.entry({ source, baking, part: "textures" });
    const textureEntry = (index: number) => this.entry({ source, baking, part: "texture", index });
    // The small textures entry first, then every texture side by side with the geometry, each compressed as soon as
    // its files decode; those of a single colour are made here.
    // The geometry decodes as soon as it arrives, and each texture downloads and decodes while the device gets ready.
    const geometry = geometryEntry.load().then((bytes) => bytes && decodeGeometry(bytes));
    const listed = await texturesEntry.load();
    const images = listed
      ? decodeTextures(listed).map(async (fill, index) => {
          const bytes = fill ? undefined : await textureEntry(index).load();
          return fill ?? (bytes && (await decodeImage(bytes, decodeFile)));
        })
      : undefined;
    const reading =
      images &&
      scoped(await device, () =>
        Promise.all(
          images.map(async (pending) => {
            const image = await pending;
            return image && (await encoder).encode(image);
          }),
        ),
      );
    const stored = await geometry;
    const read = await reading;
    const textures = read?.filter((texture) => texture !== undefined);
    // A cache missing the mesh's geometry or some of its textures merges it again.
    if (stored && textures && textures.length === read?.length) return new MergedMesh({ ...stored, format: (await encoder).format, textures }, reflections);
    const { build } = await import("@drawcall/merge/build");
    const baked = await session((renderer) =>
      scoped(deviceOf(renderer), async () => {
        const object = await source({ manager: this.manager });
        if (!baking) return build(object, renderer);
        const { bake } = await import("@drawcall/bake");
        return build(object, renderer, (input) => bake(input, deviceOf(renderer), baking), baking.interior && baking.lamps);
      }),
    );
    const save = async () => {
      // Browsers store no entries: their cache only warns, once, that the mesh was merged here.
      if (!encodeFile) return geometryEntry.save(new Uint8Array(0));
      await geometryEntry.save(await encodeGeometry(baked));
      await texturesEntry.save(encodeTextures(baked.images));
      // Which textures need entries is known only now; their entries depend on nothing the build reads.
      await Promise.all(
        baked.images.map(async (image, index) => {
          if (fillOf(image.pixels)) return;
          const entry = textureEntry(index);
          await entry.load();
          await entry.save(await encodeImage(image, encodeFile));
        }),
      );
    };
    const blocks = await encoder;
    const [encoded] = await Promise.all([scoped(await device, () => Promise.all(baked.images.map((image) => blocks.encode(image)))), save()]);
    return new MergedMesh({ ...baked, format: blocks.format, textures: encoded }, reflections);
  }

  /** The entry of what `dependencies` derive, by name. Bump the version when the build, the AO bake or a stored layout changes. */
  private entry(dependencies: Record<string, Value>): CacheEntry {
    return new CacheEntry({
      version: "@drawcall/mesh@14",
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

const devices = new Map<Platform, Promise<GPUDevice>>();

/** `platform`'s device for compressing textures, one for every load, until it is lost. */
function encodingDevice(platform: Platform): Promise<GPUDevice> {
  let device = devices.get(platform);
  if (!device) {
    devices.set(platform, (device = platform.device()));
    // A failed request, such as while the GPU process restarts, or a lost device, is replaced at the next load.
    device.then(
      (gpu) => gpu.lost.then(() => devices.delete(platform)),
      () => devices.delete(platform),
    );
  }
  return device;
}
