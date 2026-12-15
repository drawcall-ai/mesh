import { CacheEntry } from "@drawcall/cache";
import { bakingOf, type BakeOptions } from "@drawcall/bake/options";
import { MergedMesh } from "@drawcall/merge";
import { BlockEncoder } from "./blocks.ts";
import { Loader, type Object3D } from "three/webgpu";
import { readMerged } from "./merged/read.ts";
import { BIN } from "./merged/schema.ts";
import { browser } from "./platform/browser.ts";
import type { Platform } from "./platform/platform.ts";

export interface MeshRequest {
  /**
   * Creates the static scene to merge, its textures loaded. Write it inline in the load: the cache plugin warms it from
   * its source in Node, so it may use only globals, its own declarations and what it imports dynamically.
   */
  source: () => Object3D | Promise<Object3D>;
  /**
   * How to bake what the source holds: its point and spot lights into a light map, its reflection probes into
   * cubemaps, and AO where asked. Materials kept as they are, and transparent ones, receive none.
   */
  bake?: BakeOptions;
}

/**
 * Merges a static scene into as few draws as its materials allow, with what it bakes, light, AO and reflection probes,
 * stored in @drawcall/cache keyed by the source function and the bake options: its geometry and what was baked, and its
 * textures as image files, which each page block-compresses on its GPU, BC7 or ASTC 4x4. The cache plugin warms each
 * literal `new CachedMeshLoader().loadAsync({ ... })` in Node, so browsers read the merged mesh without running the
 * source. Deploy the warmed files with the page.
 */
export class CachedMeshLoader extends Loader<MergedMesh, MeshRequest> {
  /** Where the loader runs. */
  protected readonly platform: Platform = browser;

  /** Load as `loadAsync` does, calling back. */
  override load(request: MeshRequest, onLoad: (mesh: MergedMesh) => void, _onProgress?: unknown, onError?: (error: unknown) => void): void {
    this.loadAsync(request).then(onLoad, (error: unknown) => {
      if (!onError) throw error;
      onError(error);
    });
  }

  /** The merged mesh. It draws with WebGPURenderer on WebGPU only. */
  override async loadAsync({ source, bake }: MeshRequest): Promise<MergedMesh> {
    const baking = bakingOf(bake);
    // The encoder that compresses the textures gets ready while the entries download.
    const lease = leaseEncoder(this.platform);
    try {
      const { resolve, compute, decodeFile } = this.platform;
      const entry = new CacheEntry({
        version: "@drawcall/mesh@30",
        inputs: { source, baking },
        resolve: ({ source }) => resolve(source),
        compute: ({ baking }, object) => compute(object, baking, lease.encoder),
      });
      const [json, bin] = await settled([entry.load("merged.gltf"), entry.load(BIN)]);
      const read = readMerged(json, decodeFile, bin, (uri) => entry.load(uri));
      const textures = settled(
        read.textures.map(async (pending) => {
          const { header, file } = await pending;
          return (await lease.encoder).encode(header, () => decodeFile(file));
        }),
      );
      const [merged, encoded] = await settled([read.merged, textures]);
      return new MergedMesh({ ...merged, format: (await lease.encoder).format, textures: encoded });
    } finally {
      lease.release();
    }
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
