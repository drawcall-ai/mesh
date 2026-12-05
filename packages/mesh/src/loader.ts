import { CacheEntry, type Value } from "@drawcall/cache";
import { bakingOf, type BakeOptions, type Baking } from "@drawcall/bake/options";
import { deviceOf } from "@drawcall/bindless";
import { MergedMesh, type MergedData } from "@drawcall/merge";
import { BlockEncoder } from "./blocks.ts";
import { Loader, type Object3D } from "three/webgpu";
import { readMerged } from "./merged/read.ts";
import { BIN } from "./merged/schema.ts";
import { browser } from "./platform/browser.ts";
import type { Platform } from "./platform/platform.ts";

export interface MeshRequest {
  /**
   * Creates the static scene to merge, its textures loaded: one object, or a list of parts, each merged into a mesh of
   * its own and baked with the others at once. Write it inline in the load: the cache plugin warms it from its source
   * in Node, so it may use only globals, its own declarations and what it imports dynamically.
   */
  source: () => Object3D | Object3D[] | Promise<Object3D | Object3D[]>;
  /**
   * How to bake what the source holds: its point and spot lights into a light map, unless `light` is false, its
   * reflection probes into cubemaps, and AO where asked. Materials kept as they are, and transparent ones, receive
   * none. A part's root, or a single object, sets its own `ao`, `light` and `density` in `userData.bake`, as
   * `PartBakeOptions`.
   */
  bake?: BakeOptions;
}

/**
 * Merges a static scene into as few draws as its materials allow, with what it bakes, light, AO and reflection probes,
 * stored in @drawcall/cache keyed by the source function and the bake options: its geometry and what was baked, and its
 * textures as image files, which each page block-compresses on its GPU, BC7 or ASTC 4x4. The cache plugin warms each
 * literal `new CachedMeshLoader().loadAsync({ ... })` in Node, so browsers read the merged mesh without running the
 * source; a browser that misses merges it for itself.
 */
export class CachedMeshLoader extends Loader<MergedMesh | MergedMesh[], MeshRequest> {
  /** Where the loader runs. */
  protected readonly platform: Platform = browser;

  /** Load as `loadAsync` does, calling back with the merged mesh, or for a source of parts, the merged meshes. */
  override load(request: MeshRequest, onLoad: (mesh: MergedMesh | MergedMesh[]) => void, _onProgress?: unknown, onError?: (error: unknown) => void): void {
    this.loadAsync(request).then(onLoad, (error: unknown) => {
      if (!onError) throw error;
      onError(error);
    });
  }

  /**
   * The merged mesh, or for a source that gives a list of parts, a merged mesh per part, in order. They draw with
   * WebGPURenderer on WebGPU only.
   */
  override loadAsync(request: MeshRequest & { source: () => Object3D | Promise<Object3D> }): Promise<MergedMesh>;
  override loadAsync(request: MeshRequest & { source: () => Object3D[] | Promise<Object3D[]> }): Promise<MergedMesh[]>;
  override loadAsync(request: MeshRequest): Promise<MergedMesh | MergedMesh[]>;
  override async loadAsync({ source, bake }: MeshRequest): Promise<MergedMesh | MergedMesh[]> {
    const baking = bakingOf(bake);
    // The encoder that compresses the textures gets ready while the entries download.
    const lease = leaseEncoder(this.platform);
    try {
      const merged = await this.loadMerged(source, baking, lease.encoder);
      const meshes = MergedMesh.parts(merged);
      return merged.listed ? meshes : meshes[0];
    } finally {
      lease.release();
    }
  }

  /** The merged mesh as the cache holds it, or merged, stored, then compressed by `encoder`. */
  private async loadMerged(source: MeshRequest["source"], baking: Baking, encoder: Promise<BlockEncoder>): Promise<MergedData> {
    const { session, write, decodeFile } = this.platform;
    // The glTF's JSON, and each file it names by URI, its binary file and its textures' image files, in entries of
    // their own.
    const jsonEntry = this.entry({ source, baking, stored: "gltf" });
    const fileEntry = (uri: string) => this.entry({ source, baking, stored: "file", uri });
    // The binary file downloads beside the JSON; once the JSON arrives, every texture downloads beside the binary file
    // and is decoded and compressed once a round of the encoder takes it, while the geometry decodes once its file
    // arrives.
    const bin = fileEntry(BIN).load();
    // Handled here: where the JSON is stored, the read awaits it, a failure failing the load there; where it is not, the
    // mesh merges again and the binary file's load is moot.
    bin.catch(() => {});
    const json = await jsonEntry.load();
    const read = json && readMerged(json, decodeFile, bin, (uri) => fileEntry(uri).load());
    const reading =
      read &&
      settled(
        read.textures.map(async (pending) => {
          const texture = await pending;
          return texture && (await encoder).encode(texture.header, () => decodeFile(texture.file));
        }),
      );
    const [stored, cachedTextures] = await settled([read?.merged, reading, ...(read?.textures ?? [])]);
    const textures = cachedTextures?.filter((texture) => texture !== undefined);
    // A cache missing the mesh's JSON, its binary file or some of its textures merges it again.
    if (stored && textures && textures.length === cachedTextures?.length) return { ...stored, format: (await encoder).format, textures };
    const { build, capture } = await import("@drawcall/merge/build");
    const built = await session((renderer) =>
      scoped(deviceOf(renderer), async () => {
        const object = await source();
        return build(object, renderer, async (input) => {
          const { bake } = await import("@drawcall/bake");
          return bake(input, deviceOf(renderer), baking);
        });
      }),
    );
    const blocks = await encoder;
    const builtTextures = await settled(built.images.map(({ pixels, ...header }) => blocks.encode(header, async () => pixels)));
    // The reflection probes captured as the merged mesh stands, lit by what was baked.
    const { probes } = built;
    const merged = probes
      ? {
          ...built,
          probes: {
            ...probes,
            faces: await session((renderer) =>
              scoped(deviceOf(renderer), () => capture({ ...built, format: blocks.format, textures: builtTextures }, renderer, baking.resolution)),
            ),
          },
        }
      : built;
    // Browsers store no entries: their cache only warns, once, that the mesh was merged here.
    if (!write) await jsonEntry.save(new Uint8Array(0));
    else {
      const written = await write(merged);
      // Which files need entries is known only now; their entries depend on nothing the build reads. The JSON is saved
      // after them, so that a cache holding it holds them.
      await Promise.all(
        written.files.map(async ({ uri, file }) => {
          const entry = fileEntry(uri);
          await entry.load();
          await entry.save(file);
        }),
      );
      await jsonEntry.save(written.json);
    }
    return { ...merged, format: blocks.format, textures: builtTextures };
  }

  /** The entry of what `dependencies` derive, by name. Bump the version when the build, the bake or a stored layout changes. */
  private entry(dependencies: Record<string, Value>): CacheEntry {
    return new CacheEntry({
      version: "@drawcall/mesh@25",
      dependencies: Object.fromEntries(Object.entries(dependencies).map(([name, value]) => [name, { value }])),
    });
  }
}

/**
 * The values of `promises`, all awaited at once, so that each has a handler from the start, once every one has
 * settled, or the first, in order, of their failures: a load releases the encoder it shares only once none of its
 * encodes still runs.
 */
async function settled<T extends readonly unknown[] | []>(promises: T): Promise<{ -readonly [K in keyof T]: Awaited<T[K]> }> {
  await Promise.allSettled(promises);
  return Promise.all(promises);
}

/**
 * `work` on `device`, a session's own, failing with the first GPU error it caused, which WebGPU otherwise only logs, so
 * that nothing broken is stored. A GPU error wins over `work`'s own, which may follow from it.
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

/** A block encoder that the loads in flight share, and how many they are. */
interface SharedEncoder {
  encoder: Promise<BlockEncoder>;
  loads: number;
}

/** Per platform, the encoder its loads in flight share. */
const encoders = new Map<Platform, SharedEncoder>();

/**
 * `platform`'s block encoder, leased to one more load until it calls `release`: the last load to release it destroys it
 * and its device, so that a page between loads keeps neither.
 */
function leaseEncoder(platform: Platform): { encoder: Promise<BlockEncoder>; release(): void } {
  const shared = encoders.get(platform) ?? share(platform);
  shared.loads++;
  return {
    encoder: shared.encoder,
    release() {
      if (--shared.loads > 0) return;
      forget(platform, shared);
      shared.encoder.then(
        (encoder) => encoder.destroy(),
        () => {},
      );
    },
  };
}

/**
 * A new encoder on a device of `platform`'s own, shared until it is forgotten: once its last load releases it, its
 * request fails, such as while the GPU process restarts, or its device is lost, the next load gets a new one.
 */
function share(platform: Platform): SharedEncoder {
  const shared: SharedEncoder = {
    encoder: platform.device().then((device) => {
      device.lost.then(() => forget(platform, shared));
      return BlockEncoder.on(device);
    }),
    loads: 0,
  };
  // Handled here until a load awaits it, after the JSON or the whole build: a failure fails each load there.
  shared.encoder.catch(() => forget(platform, shared));
  encoders.set(platform, shared);
  return shared;
}

function forget(platform: Platform, shared: SharedEncoder): void {
  if (encoders.get(platform) === shared) encoders.delete(platform);
}
