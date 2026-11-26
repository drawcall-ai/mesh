import { bindless, bindlessDevice, deviceOf } from "@drawcall/bindless";
import { CachedMergedMeshLoader, MergedMesh } from "@drawcall/mesh";
import { DirectionalLight, HemisphereLight, PerspectiveCamera, RenderTarget, Scene, WebGPURenderer, type Object3D } from "three/webgpu";
import { expect, test } from "vitest";
import { build } from "../../src/build/index.js";
import { decode, encode } from "../../src/codec.js";
import { BLOCK_FORMATS } from "../../src/data.js";
import { inline, scene } from "../scene.js";

const adapter = await navigator.gpu.requestAdapter();
// Resource tables need Chrome's experimental feature, and on SwiftShader lose the device at the first draw in Chrome
// 159.
const noTables = adapter?.info.architecture === "swiftshader" || !adapter?.features.has("chromium-experimental-sampling-resource-table");

/**
 * `object` lit and drawn from a fixed camera, as RGBA8 bytes: a sun from the side casts shadows the camera sees, a
 * light from behind it puts highlights in view.
 */
async function draw(renderer: WebGPURenderer, object: Object3D): Promise<Uint8Array> {
  const sun = new DirectionalLight("#ffffff", 2);
  sun.position.set(-3, 4, 1.5);
  sun.castShadow = true;
  const key = new DirectionalLight("#ffffff", 1.5);
  key.position.set(2, 4, 3);
  const stage = new Scene().add(object, sun, key, new HemisphereLight("#ffffff", "#555555", 1.5));
  const camera = new PerspectiveCamera(40, 1, 0.1, 50);
  camera.position.set(2.5, 2.4, 3.2);
  camera.lookAt(0, 0.4, 0);
  const target = new RenderTarget(192, 192, { samples: 4 });
  renderer.setRenderTarget(target);
  renderer.render(stage, camera);
  renderer.setRenderTarget(null);
  const pixels = await renderer.readRenderTargetPixelsAsync(target, 0, 0, 192, 192);
  target.dispose();
  return new Uint8Array(pixels);
}

/** The share of pixels whose colour differs between two images by more than block compression moves it. */
function outliers(a: Uint8Array, b: Uint8Array): number {
  let count = 0;
  for (let i = 0; i < a.length; i += 4) if (Math.abs(a[i] - b[i]) + Math.abs(a[i + 1] - b[i + 1]) + Math.abs(a[i + 2] - b[i + 2]) > 48) count++;
  return count / (a.length / 4);
}

for (const tables of [false, true])
  test.skipIf(tables && noTables)(`draws like its source, sampling through ${tables ? "resource tables" : "texture arrays"}`, async () => {
    // Texture arrays on three's own device, as most pages have it; resource tables on one with every feature.
    const renderer = new WebGPURenderer(tables ? { device: await bindlessDevice() } : {});
    await renderer.init();
    const device = deviceOf(renderer);
    const errors: string[] = [];
    device.addEventListener("uncapturederror", (event) => errors.push(event.error.message));
    renderer.shadowMap.enabled = true;
    expect(bindless(renderer, { tables }).tables).toBe(tables);
    const before = await draw(renderer, scene());
    // A page that misses builds the scene itself; one that hits decodes it as Node stored it.
    const built = await new CachedMergedMeshLoader().loadAsync({ source: inline(() => scene(), "scene") });
    // Every block format the device samples, as Node stores them.
    const formats = BLOCK_FORMATS.filter((format) => device.features.has(format === "bc7" ? "texture-compression-bc" : "texture-compression-astc"));
    const stored = await Promise.all((await build(scene(), renderer, formats)).map(async (merged) => new MergedMesh(await decode(await encode(merged)))));
    // Losing any map, transform or shadow flag of the scene moves over 0.5% of the pixels; compression moves far fewer.
    for (const after of [built, ...stored]) {
      expect(outliers(before, await draw(renderer, after))).toBeLessThan(0.002);
      // Its textures go, so that the next mesh, of another format, has the texture arrays to itself.
      after.dispose();
      // Resource tables free a released texture at once; texture arrays keep its layer for the next.
      if (tables) expect(bindless(renderer).byteLength).toBe(0);
      bindless(renderer).dispose();
    }
    await device.queue.onSubmittedWorkDone();
    expect(errors).toEqual([]);
    await renderer.dispose();
    device.destroy();
  });
