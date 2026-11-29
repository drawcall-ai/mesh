import { CachedMeshLoader, MergedMaterial, bindless, bindlessDevice, type MergedMesh } from "@drawcall/mesh";
import { mix, pass, smoothstep, uniform, uv, vec3, vec4 } from "three/tsl";
import {
  Group,
  HalfFloatType,
  Mesh,
  MeshBasicNodeMaterial,
  NeutralToneMapping,
  PCFShadowMap,
  PerspectiveCamera,
  RenderPipeline,
  RenderTarget,
  Scene,
  WebGPURenderer,
  type Object3D,
} from "three/webgpu";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { bloom } from "three/addons/tsl/display/BloomNode.js";
import { inside } from "./cabin.ts";
import { exhaust, outside } from "./hull.ts";
import { ENVIRONMENT, space } from "./space.ts";

const $ = (id: string) => {
  const element = document.getElementById(id);
  if (!element) throw new Error(`#${id} is missing`);
  return element;
};
const status = $("status");
const canvas = $("stage");
if (!(canvas instanceof HTMLCanvasElement)) throw new Error("#stage is not a canvas");
const fmt = (n: number) => n.toLocaleString("en-US");
const mb = (bytes: number) => `${(bytes / 2 ** 20).toFixed(1)} MB`;

const scene = new Scene();
const camera = new PerspectiveCamera(30, 1, 0.1, 8000);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
/** Where the camera stands, and the exposure for the light there: the star's outside, the lamps' and screens' inside. */
const places = {
  outside: { position: [-25, 6, -37], target: [-3, 0.5, -8], fov: 46, exposure: 1.2 },
  bridge: { position: [0.9, 2, 4.5], target: [-0.2, 0.9, 12], fov: 70, exposure: 1.6 },
  corridor: { position: [0.3, 1.6, -15.2], target: [0, 1.3, 4], fov: 65, exposure: 1.4 },
};
type Place = keyof typeof places;
const isPlace = (value: string): value is Place => value in places;
let place: Place = "outside";

try {
  const renderer = new WebGPURenderer({ canvas, device: await bindlessDevice(), trackTimestamp: true });
  await renderer.init();
  // Before a merged material first compiles, which would make them with the default options.
  const textures = bindless(renderer);
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.toneMapping = NeutralToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = PCFShadowMap;

  // The outside, lit by space through its AO, and the inside, the bridge and corridor, with their lamps and what glows,
  // its screens and strips, baked into a light map, a reflection probe each, and AO through which the canopy lets space
  // in.
  let started = performance.now();
  const loads = await Promise.all([
    new CachedMeshLoader().loadAsync({
      source: async () => (await import("./hull.ts")).outside(),
      bake: { ao: true },
    }),
    new CachedMeshLoader().loadAsync({
      source: async () => (await import("./cabin.ts")).inside({ merge: true }),
      bake: { ao: true, emissive: true },
    }),
  ]);
  const mergedMs = performance.now() - started;
  const merged = new Group().add(...loads);
  started = performance.now();
  // The ship as it was, for comparison: its lamps live lights, without shadows.
  const original = new Group().add(outside(), inside({ merge: false }));
  const originalMs = performance.now() - started;
  scene.add(original, merged, exhaust());
  space(scene, renderer);

  // Each merged draw, with a material showing what was baked alone, as a light grey surface shows it: the lamps' light
  // and space's through the AO.
  const draws: { mesh: Mesh; material: MergedMaterial; baked: MeshBasicNodeMaterial }[] = [];
  for (const load of loads satisfies MergedMesh[]) {
    const { occlusion, irradiance: lamps } = load;
    if (!occlusion) throw new Error("the ship loaded without AO");
    load.traverse((mesh) => {
      if (!(mesh instanceof Mesh && mesh.material instanceof MergedMaterial)) return;
      const material = mesh.material;
      const baked = new MeshBasicNodeMaterial({ side: material.side });
      const light = lamps ? lamps.add(occlusion.mul(ENVIRONMENT)) : vec3(occlusion.mul(ENVIRONMENT));
      baked.colorNode = vec4(light.mul(0.6 / Math.PI), material.colorNode.w);
      [baked.transparent, baked.opacityNode] = [material.transparent, material.opacityNode];
      draws.push({ mesh, material, baked });
    });
  }

  // A photograph of the scene, antialiased: exposed, its engines, screens and the star glowing into their
  // surroundings, its corners darkened, then tone mapped.
  const exposure = uniform(1);
  const pipeline = new RenderPipeline(renderer);
  const exposed = pass(scene, camera, { samples: 4 }).getTextureNode().mul(exposure);
  const vignette = mix(1, 0.7, smoothstep(0.3, 0.8, uv().sub(0.5).length()));
  pipeline.outputNode = exposed.add(bloom(exposed.min(30), 0.12, 0.2, 0.9)).mul(vignette);

  type View = "merged" | "original" | "baked";
  let view: View = "merged";
  /** Show what `view` draws from `place`. */
  const show = () => {
    original.visible = view === "original";
    merged.visible = !original.visible;
    exposure.value = places[place].exposure;
    for (const { mesh, material, baked } of draws) {
      mesh.material = view === "baked" ? baked : material;
      // The depth a merged material draws first, which the baked view's material would not match to the bit.
      for (const depth of mesh.children) depth.visible = view !== "baked";
    }
  };
  const go = (next: Place) => {
    place = next;
    const { position, target, fov } = places[place];
    camera.position.fromArray(position);
    controls.target.fromArray(target);
    camera.fov = fov;
    camera.updateProjectionMatrix();
    controls.update();
  };
  const resize = () => {
    const { width, height } = canvas.getBoundingClientRect();
    renderer.setSize(width, height, false);
    camera.aspect = width / Math.max(1, height);
    camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(canvas);
  resize();

  // Before and after, from outside and on the bridge: the scene drawn into a target as the photograph's pass draws it,
  // without the post-processing both share. three renders a shadow map once per frame and camera, so each frame draws
  // through a camera of its own; draws are counted on a steady frame, after the first.
  const target = new RenderTarget(canvas.width, canvas.height, { type: HalfFloatType, samples: 4 });
  const frame = () => {
    renderer.setRenderTarget(target);
    renderer.render(scene, camera.clone());
    renderer.setRenderTarget(null);
  };
  const median = (times: number[]) => times.sort((a, b) => a - b)[times.length >> 1];
  const views = [
    ["original", "outside"],
    ["merged", "outside"],
    ["original", "bridge"],
    ["merged", "bridge"],
  ] as const;
  const look = ([next, from]: (typeof views)[number]) => {
    view = next;
    go(from);
    show();
  };
  /**
   * Draws and triangles of each of `views`, counted on a steady frame of the camera itself, whose shadow map three keeps
   * from frame to frame, then GPU and CPU time per frame, medians over 9 runs of 20 frames, the views taking turns, each
   * run after two frames untimed: a view timed alone, or first, would carry the warming of what it draws.
   */
  const measure = async () => {
    const counts: { drawCalls: number; triangles: number }[] = [];
    for (const next of views) {
      look(next);
      for (let i = 0; i < 12; i++) frame();
      await renderer.resolveTimestampsAsync("render");
      renderer.render(scene, camera);
      renderer.info.reset();
      renderer.render(scene, camera);
      counts.push({ drawCalls: renderer.info.render.drawCalls, triangles: renderer.info.render.triangles });
    }
    const times = views.map(() => ({ gpu: [] as number[], cpu: [] as number[] }));
    for (let run = 0; run < 9; run++)
      for (const [i, next] of views.entries()) {
        look(next);
        for (let f = 0; f < 2; f++) frame();
        await renderer.resolveTimestampsAsync("render");
        const start = performance.now();
        for (let f = 0; f < 20; f++) frame();
        times[i].cpu.push((performance.now() - start) / 20);
        times[i].gpu.push(((await renderer.resolveTimestampsAsync("render")) ?? NaN) / 20);
      }
    return views.map((_, i) => ({ ...counts[i], gpu: median(times[i].gpu), cpu: median(times[i].cpu) }));
  };
  /** How long the first frame of `next` takes, which compiles its pipelines and uploads what its load left for it. */
  const firstFrame = async (next: View) => {
    view = next;
    show();
    const start = performance.now();
    await renderer.compileAsync(scene, camera);
    frame();
    await renderer.readRenderTargetPixelsAsync(target, 0, 0, 1, 1);
    return performance.now() - start;
  };
  go("outside");
  const original0 = await firstFrame("original");
  // The textures three holds beyond the bindless ones, counted from here: the light map and the probes' cubemaps.
  const held = renderer.info.memory.texturesSize;
  const first = { original: original0, merged: await firstFrame("merged") };
  const [originalOut, mergedOut, originalIn, mergedIn] = await measure();
  // Each array once, as attributes interleaved in one buffer share it.
  const geometryBytes = (object: Object3D) => {
    const arrays = new Set<{ byteLength: number }>();
    object.traverse((node) => {
      if (!(node instanceof Mesh)) return;
      const { attributes, index } = node.geometry;
      for (const attribute of [...Object.values(attributes), index]) if (attribute) arrays.add(attribute.array);
    });
    return [...arrays].reduce((sum, array) => sum + array.byteLength, 0);
  };
  const ms = (time: number) => `${time.toFixed(2)} ms`;
  const pair = (a: string, b: string) => `${a} / ${b}`;
  const rows = [
    ["", "Original", "Merged"],
    ["Draw calls, outside / bridge", pair(fmt(originalOut.drawCalls), fmt(originalIn.drawCalls)), pair(fmt(mergedOut.drawCalls), fmt(mergedIn.drawCalls))],
    ["Triangles, outside / bridge", pair(fmt(originalOut.triangles), fmt(originalIn.triangles)), pair(fmt(mergedOut.triangles), fmt(mergedIn.triangles))],
    ["GPU, outside / bridge", pair(ms(originalOut.gpu), ms(originalIn.gpu)), pair(ms(mergedOut.gpu), ms(mergedIn.gpu))],
    ["CPU, outside / bridge", pair(ms(originalOut.cpu), ms(originalIn.cpu)), pair(ms(mergedOut.cpu), ms(mergedIn.cpu))],
    ["Baked texture memory", "–", mb(textures.byteLength + renderer.info.memory.texturesSize - held)],
    ["Geometry memory", mb(geometryBytes(original)), mb(geometryBytes(merged))],
    [
      "Loaded, first frame",
      `${fmt(Math.round(originalMs))} + ${fmt(Math.round(first.original))} ms`,
      `${fmt(Math.round(mergedMs))} + ${fmt(Math.round(first.merged))} ms`,
    ],
  ];
  $("stats").innerHTML = rows
    .map((row, i) => `<tr>${row.map((cell, c) => `<td class="${c ? "num" : ""}${i ? "" : " head"}">${cell}</td>`).join("")}</tr>`)
    .join("");
  status.textContent = `${fmt(mergedOut.drawCalls)} draw calls instead of ${fmt(originalOut.drawCalls)}`;
  target.dispose();

  // The controls.
  const choose = (group: string, key: string, apply: (value: string) => void) => {
    const buttons = $(group).querySelectorAll<HTMLButtonElement>("button");
    const pick = (value: string) => {
      apply(value);
      for (const button of buttons) button.setAttribute("aria-pressed", String(button.dataset[key] === value));
    };
    $(group).addEventListener("click", (event) => event.target instanceof HTMLButtonElement && pick(event.target.dataset[key] ?? ""));
    return pick;
  };
  choose("show", "show", (value) => {
    if (value === "merged" || value === "original" || value === "baked") view = value;
  })("merged");
  choose("camera", "camera", (value) => {
    if (isPlace(value)) go(value);
  })("outside");
  renderer.setAnimationLoop(() => {
    controls.update();
    show();
    pipeline.render();
  });
} catch (error) {
  status.className = "status err";
  status.textContent = `Could not load the ship (${error instanceof Error ? error.message : String(error)}).`;
  throw error;
}
