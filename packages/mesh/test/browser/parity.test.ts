import { bindless, bindlessDevice } from "@drawcall/bindless";
import { CachedMergedMeshLoader } from "@drawcall/mesh";
import { DirectionalLight, HemisphereLight, PerspectiveCamera, RenderTarget, Scene, WebGPURenderer, type Object3D } from "three/webgpu";
import { expect, test } from "vitest";
import { inline, scene } from "../scene.js";

const adapter = await navigator.gpu.requestAdapter();
// Resource tables on SwiftShader lose the device at the first draw in Chrome 159.
const swiftShader = /swiftshader/i.test(adapter?.info.description ?? "");

/** `object` lit and drawn from a fixed camera, as RGBA8 bytes. */
async function draw(renderer: WebGPURenderer, object: Object3D): Promise<Uint8Array> {
  const stage = new Scene().add(object, new HemisphereLight("#ffffff", "#555555", 1.5));
  const sun = new DirectionalLight("#ffffff", 2);
  sun.position.set(2, 4, 3);
  stage.add(sun);
  const camera = new PerspectiveCamera(40, 1, 0.1, 50);
  camera.position.set(2.5, 2.4, 3.2);
  camera.lookAt(0, 0.4, 0);
  const target = new RenderTarget(192, 192, { samples: 4 });
  renderer.setRenderTarget(target);
  renderer.render(stage, camera);
  renderer.setRenderTarget(null);
  const pixels = await renderer.readRenderTargetPixelsAsync(target, 0, 0, 192, 192);
  target.dispose();
  return new Uint8Array(pixels.buffer);
}

for (const tables of [false, true])
  test.skipIf(tables && swiftShader)(`draws like its source, sampling through ${tables ? "resource tables" : "texture arrays"}`, async () => {
    const device = await bindlessDevice();
    const renderer = new WebGPURenderer({ device });
    await renderer.init();
    expect(bindless(renderer, { tables }).tables).toBe(tables);
    // A browser that misses builds the scene itself, in the block format its GPU samples.
    const merged = await new CachedMergedMeshLoader().loadAsync({ source: inline(() => scene(), "scene") });
    const [before, after] = [await draw(renderer, scene()), await draw(renderer, merged)];
    let error = 0;
    for (let i = 0; i < before.length; i++) error += Math.abs(before[i] - after[i]);
    // Block compression changes texels by a few levels; a wrong texture, transform or factor by far more.
    expect(error / before.length).toBeLessThan(1.5);
    merged.dispose();
    bindless(renderer).dispose();
    renderer.dispose();
    device.destroy();
  });
