import { bindless, bindlessDevice } from "@drawcall/bindless";
import { CachedMergedMeshLoader } from "@drawcall/mesh";
import { DirectionalLight, HemisphereLight, PerspectiveCamera, RenderTarget, Scene, WebGPURenderer, type Object3D } from "three/webgpu";
import { expect, test } from "vitest";
import { build } from "../../src/build/index.js";
import { decode, encode } from "../../src/codec.js";
import { MergedMesh } from "../../src/mesh.js";
import { inline, scene } from "../scene.js";

const adapter = await navigator.gpu.requestAdapter();
// Resource tables need Chrome's experimental feature, and on SwiftShader lose the device at the first draw in Chrome 159.
const noTables = adapter?.info.architecture === "swiftshader" || !adapter?.features.has("chromium-experimental-sampling-resource-table");

/** `object` lit, with shadows, and drawn from a fixed camera, as RGBA8 bytes. */
async function draw(renderer: WebGPURenderer, object: Object3D): Promise<Uint8Array> {
  const sun = new DirectionalLight("#ffffff", 2);
  sun.position.set(2, 4, 3);
  sun.castShadow = true;
  const stage = new Scene().add(object, sun, new HemisphereLight("#ffffff", "#555555", 1.5));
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
    const device = await bindlessDevice();
    const errors: string[] = [];
    device.addEventListener("uncapturederror", (event) => errors.push(event.error.message));
    const renderer = new WebGPURenderer({ device });
    await renderer.init();
    renderer.shadowMap.enabled = true;
    expect(bindless(renderer, { tables }).tables).toBe(tables);
    const before = await draw(renderer, scene());
    // A page that misses builds the scene itself; one that hits decodes it as Node stored it.
    const built = await new CachedMergedMeshLoader().loadAsync({ source: inline(() => scene(), "scene") });
    const [merged] = await build(scene(), renderer, [device.features.has("texture-compression-bc") ? "bc7" : "astc"]);
    const stored = new MergedMesh(await decode(await encode(merged)));
    // A wrong texture, transform, factor or shadow flag moves whole areas, such as the leaf's cut-out shadow (over 1%).
    for (const after of [built, stored]) {
      expect(outliers(before, await draw(renderer, after))).toBeLessThan(0.002);
      after.dispose();
    }
    bindless(renderer).dispose();
    await device.queue.onSubmittedWorkDone();
    expect(errors).toEqual([]);
    await renderer.dispose();
    device.destroy();
  });
