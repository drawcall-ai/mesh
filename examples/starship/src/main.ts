import { CachedMeshLoader, MergedMaterial, bindless, bindlessDevice, type MergedMesh } from "@drawcall/mesh";
import { Headset } from "@drawcall/mesh-example-headset";
import { mix, pass, smoothstep, uniform, uv, vec3, vec4 } from "three/tsl";
import {
  Group,
  HalfFloatType,
  MathUtils,
  Mesh,
  MeshBasicNodeMaterial,
  NeutralToneMapping,
  PCFShadowMap,
  PerspectiveCamera,
  RenderPipeline,
  RenderTarget,
  Scene,
  Texture,
  Vector3,
  WebGPURenderer,
  type Object3D,
} from "three/webgpu";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { bloom } from "three/addons/tsl/display/BloomNode.js";
import { ROOMS, inside } from "./cabin.ts";
import { exhaust, outside } from "./hull.ts";
import { ENVIRONMENT, space } from "./space.ts";

const $ = (id: string) => {
  const element = document.getElementById(id);
  if (!element) throw new Error(`#${id} is missing`);
  return element;
};
const status = $("status");
const report = (text: string) => {
  status.className = "status";
  status.textContent = text;
};
const fail = (doing: string) => (error: unknown) => {
  status.className = "status err";
  status.textContent = `Could not ${doing} (${error instanceof Error ? error.message : String(error)}).`;
};
const canvas = $("stage");
if (!(canvas instanceof HTMLCanvasElement)) throw new Error("#stage is not a canvas");

const scene = new Scene();
const camera = new PerspectiveCamera(30, 1, 0.1, 8000);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
const places = {
  outside: { position: [-38, 10, -48], target: [-2, -1.5, -9], fov: 42 },
  bridge: { position: [-1.5, 1.7, 5], target: [1.2, 1, 11], fov: 75 },
  corridor: { position: [0.3, 1.6, -15.2], target: [0, 1.3, 4], fov: 65 },
};
type Place = keyof typeof places;
type View = "merged" | "original" | "baked";
/** The exposure for the star's light outside, and in each room for its lamps' and screens', eased over the half metre outside its walls. */
const OUTSIDE = 1.1;
const exposures = [
  { box: ROOMS.bridge, exposure: 2.2 },
  { box: ROOMS.corridor, exposure: 1.4 },
];
const exposureAt = (at: Vector3) =>
  exposures.reduce((total, { box, exposure }) => total * (exposure / OUTSIDE) ** (1 - MathUtils.smoothstep(box.distanceToPoint(at), 0, 0.5)), OUTSIDE);

try {
  const renderer = new WebGPURenderer({ canvas, device: await bindlessDevice({ xrCompatible: true }) });
  renderer.xr.enabled = true;
  await renderer.init();
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.toneMapping = NeutralToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = PCFShadowMap;

  // The merged meshes, below the base the page is served at, such as /mesh/starship/ on GitHub Pages.
  const basePath = `${import.meta.env.BASE_URL}_cache/`;

  // The outside, lit by space through its AO, with what glows, its engines, windows and lights, baked into a light map;
  // and the inside, the bridge and corridor, with their lamps and what glows, its screens and strips, a reflection probe
  // each, and AO through which the canopy lets space in.
  let started = performance.now();
  const loads = await Promise.all([
    new CachedMeshLoader(undefined, { basePath }).loadAsync({
      source: async () => (await import("./hull.ts")).outside(),
      bake: { ao: true, emissive: true },
    }),
    new CachedMeshLoader(undefined, { basePath }).loadAsync({
      source: async () => (await import("./cabin.ts")).inside({ merge: true }),
      bake: { ao: true, emissive: true },
    }),
  ]);
  const loaded = { merged: performance.now() - started, original: 0 };
  const merged = new Group().add(...loads);
  started = performance.now();
  // The ship as it was, for comparison: its lamps live lights, without shadows.
  const original = new Group().add(outside(), inside({ merge: false }));
  loaded.original = performance.now() - started;
  scene.add(original, merged, exhaust());
  const sun = space(scene, renderer);

  // Each merged draw, with a material showing what was baked alone, as a light grey surface shows it: the light map's
  // light and space's through the AO.
  const draws: { mesh: Mesh; material: MergedMaterial; baked: MeshBasicNodeMaterial }[] = [];
  for (const load of loads satisfies MergedMesh[]) {
    const { occlusion, irradiance } = load;
    if (!occlusion || !irradiance) throw new Error("the ship loaded without baking");
    load.traverse((mesh) => {
      if (!(mesh instanceof Mesh && mesh.material instanceof MergedMaterial)) return;
      const material = mesh.material;
      const baked = new MeshBasicNodeMaterial({ side: material.side });
      baked.colorNode = vec4(irradiance.add(occlusion.mul(ENVIRONMENT)).mul(0.6 / Math.PI), material.colorNode.w);
      [baked.transparent, baked.opacityNode] = [material.transparent, material.opacityNode];
      draws.push({ mesh, material, baked });
    });
  }

  // A photograph of the scene, antialiased: exposed for where the camera is, its engines, screens and the star glowing
  // into their surroundings, its corners darkened, then tone mapped. In a headset, exposed and tone mapped alone.
  const exposure = uniform(OUTSIDE);
  const pipeline = new RenderPipeline(renderer);
  const exposed = pass(scene, camera, { samples: 4 }).getTextureNode().mul(exposure);
  const vignette = mix(1, 0.65, smoothstep(0.3, 0.85, uv().sub(0.5).length()));
  pipeline.outputNode = exposed.add(bloom(exposed.min(30), 0.14, 0.3, 0.9)).mul(vignette);
  const headset = await Headset.find(renderer, vec3(exposure), fail("show the scene in VR"));

  const show = (view: View) => {
    original.visible = view === "original";
    merged.visible = !original.visible;
    for (const { mesh, material, baked } of draws) mesh.material = view === "baked" ? baked : material;
    sun.shadow.needsUpdate = true;
  };
  const go = (place: Place) => {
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

  // Before and after, outside and on the bridge: draw calls, CPU time per frame, memory, and the time to load and draw
  // the first frame. Each frame draws into a target without the post-processing both share.
  const target = new RenderTarget(canvas.width, canvas.height, { type: HalfFloatType, samples: 4 });
  const frames = (count: number) => {
    renderer.setRenderTarget(target);
    for (let i = 0; i < count; i++) renderer.render(scene, camera);
    renderer.setRenderTarget(null);
  };
  const finished = () => renderer.readRenderTargetPixelsAsync(target, 0, 0, 1, 1);
  const first = async (view: View) => {
    show(view);
    const start = performance.now();
    renderer.setRenderTarget(target);
    try {
      await renderer.compileAsync(scene, camera);
    } finally {
      renderer.setRenderTarget(null);
    }
    frames(1);
    await finished();
    return performance.now() - start;
  };
  go("outside");
  const firstFrame = { original: await first("original"), merged: 0 };
  // The textures three holds beyond the bindless ones, from here: the light maps and the probes' cubemaps.
  const held = renderer.info.memory.texturesSize;
  firstFrame.merged = await first("merged");
  const looks = (["original", "merged"] as const).flatMap((view) => (["outside", "bridge"] as const).map((place) => ({ view, place })));
  const look = ({ view, place }: (typeof looks)[number]) => {
    show(view);
    go(place);
  };
  const calls = looks.map((next) => {
    look(next);
    renderer.render(scene, camera);
    renderer.info.reset();
    renderer.render(scene, camera);
    return renderer.info.render.drawCalls;
  });
  // Medians of 9 runs of 20 frames, the looks taking turns, as one timed alone, or first, would carry the warming of what it draws.
  const runs = looks.map((): number[] => []);
  for (let run = 0; run < 9; run++)
    for (const [i, next] of looks.entries()) {
      look(next);
      frames(2);
      await finished();
      const start = performance.now();
      frames(20);
      runs[i].push((performance.now() - start) / 20);
      await finished();
    }
  const cpu = runs.map((times) => times.sort((a, b) => a - b)[4]);
  /**
   * The geometry and texture memory of `object`: each array once, as attributes interleaved in one buffer share it, and
   * each image as three uploads it, as RGBA8 with every mip level, a third more.
   */
  const memory = (object: Object3D) => {
    const arrays = new Set<{ byteLength: number }>();
    const images = new Set<{ width: number; height: number }>();
    object.traverse((node) => {
      if (!(node instanceof Mesh)) return;
      for (const attribute of [...Object.values(node.geometry.attributes), node.geometry.index]) if (attribute) arrays.add(attribute.array);
      for (const value of Object.values(node.material)) if (value instanceof Texture) images.add(value.image);
    });
    const sum = (sizes: number[]) => sizes.reduce((total, size) => total + size, 0);
    return { geometry: sum([...arrays].map((array) => array.byteLength)), textures: sum([...images].map(({ width, height }) => (width * height * 16) / 3)) };
  };
  const [ms, mb] = [(time: number) => `${time.toFixed(2)} ms`, (size: number) => `${(size / 2 ** 20).toFixed(1)} MB`];
  const rows = [
    ["", "Original", "Merged"],
    ["Draw calls, outside / bridge", `${calls[0]} / ${calls[1]}`, `${calls[2]} / ${calls[3]}`],
    ["CPU per frame", `${ms(cpu[0])} / ${ms(cpu[1])}`, `${ms(cpu[2])} / ${ms(cpu[3])}`],
    ["Texture memory", mb(memory(original).textures), mb(bindless(renderer).byteLength + renderer.info.memory.texturesSize - held)],
    ["Geometry memory", mb(memory(original).geometry), mb(memory(merged).geometry)],
    ["Load + first frame", ...(["original", "merged"] as const).map((view) => `${Math.round(loaded[view])} + ${Math.round(firstFrame[view])} ms`)],
  ];
  $("stats").innerHTML = rows
    .map((row, i) => `<tr>${row.map((cell, c) => `<td class="${c ? "num" : ""}${i ? "" : " head"}">${cell}</td>`).join("")}</tr>`)
    .join("");
  report(`${calls[2]} draw calls instead of ${calls[0]}`);
  target.dispose();

  // The controls.
  const choose = <T extends string>(group: string, apply: (value: T) => void, values: readonly T[]) => {
    const buttons = $(group).querySelectorAll<HTMLButtonElement>("button");
    const pick = (value: T) => {
      apply(value);
      for (const button of buttons) button.setAttribute("aria-pressed", String(button.dataset.value === value));
    };
    $(group).addEventListener("click", ({ target }) => {
      const value = target instanceof HTMLButtonElement ? values.find((v) => v === target.dataset.value) : undefined;
      if (value) pick(value);
    });
    pick(values[0]);
  };
  choose("show", show, ["merged", "original", "baked"]);
  choose("camera", go, ["outside", "bridge", "corridor"]);
  $("headset").hidden = !headset;
  $("vr").addEventListener("click", () => headset?.enter(camera).catch(fail("enter VR")));
  const head = new Vector3();
  renderer.setAnimationLoop(() => {
    if (headset?.presenting) {
      exposure.value = exposureAt(headset.camera.getWorldPosition(head));
      headset.render(scene);
      return;
    }
    controls.update();
    exposure.value = exposureAt(camera.position);
    pipeline.render();
  });
} catch (error) {
  fail("load the ship")(error);
  throw error;
}
