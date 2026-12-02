import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createCanvas, requestAdapter } from "@drawcall/webgpu";
import { CachedMeshLoader, bindless, bindlessDevice } from "@drawcall/mesh";
import { DirectionalLight, HemisphereLight, PerspectiveCamera, RenderTarget, Scene, WebGPURenderer, type Object3D } from "three/webgpu";
import { afterAll, beforeAll, expect, test } from "vitest";
// The scene merge's own tests build.
import { scene } from "../../merge/test/scene.ts";

const cwd = process.cwd();
let directory = "";
beforeAll(async () => {
  directory = await mkdtemp(join(tmpdir(), "mesh-parity-"));
  process.chdir(directory);
});
afterAll(async () => {
  process.chdir(cwd);
  await rm(directory, { recursive: true, force: true });
});

/** The cache plugin tags each function a load passes inline with its identity; tests stand in for it. */
const inline = <T extends object>(fn: T, id: string): T => Object.assign(fn, { [Symbol.for("@drawcall/cache.function")]: id });

const adapter = await requestAdapter();
// Resource tables need Chrome's experimental feature.
const noTables = !adapter?.features.has("chromium-experimental-sampling-resource-table");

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
    const canvas = await createCanvas(192, 192);
    // @types/three types the canvas as the DOM's, which the Node canvas implements as far as the renderer uses it.
    const renderer = new WebGPURenderer({ canvas: canvas as unknown as HTMLCanvasElement, ...(tables ? { device: await bindlessDevice() } : {}) });
    await renderer.init();
    renderer.shadowMap.enabled = true;
    expect(bindless(renderer).tables).toBe(tables);
    const before = await draw(renderer, scene());
    // Merged and compressed by the loader as a page that misses the cache does; the stored textures it reads back
    // later are lossy files, which the loader's own tests cover.
    const merged = await new CachedMeshLoader().loadAsync({ source: inline(() => scene(), `parity ${tables}`) });
    // Losing any map, transform or shadow flag of the scene moves over 0.5% of the pixels; compression moves 0.1–0.2%,
    // as rasterizers differ.
    expect(outliers(before, await draw(renderer, merged))).toBeLessThan(0.003);
    merged.dispose();
    await renderer.dispose();
    await canvas.dispose();
  });
