import { CachedMeshLoader, MergedMaterial, bindless, bindlessDevice, materialId, type MergedMesh } from "@drawcall/mesh";
import { Fn, If, mix, pass, smoothstep, uniform, uniformArray, uv, vec3, vec4 } from "three/tsl";
import {
  Color,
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
  Texture,
  WebGPURenderer,
  type Object3D,
} from "three/webgpu";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { bloom } from "three/addons/tsl/display/BloomNode.js";
import { floorPlan } from "../public/suburban-house/floorplan.ts";
import { house as variant } from "../public/suburban-house/model.ts";
import { LAMP, outside, rooms, weather } from "./house.ts";
import { Daylight, luminanceOf } from "./sky.ts";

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
const camera = new PerspectiveCamera(30, 1, 0.1, 380);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
// The rooms from the house's floor plan: the camera inside stands in the living room, looking at its front windows.
const plan = floorPlan(variant(0).params);
const living = plan.rooms.find((room) => room.kind === "living")?.box;
if (!living) throw new Error("the house has no living room");
const places = {
  outside: { position: [21, 7.5, 30], target: [0, 4.2, 0], fov: 35 },
  inside: { position: [living.x1 - 0.35, living.y0 + 1.45, living.z0 + 0.35], target: [living.x0 + 0.8, living.y0 + 0.9, living.z1], fov: 70 },
};
type Place = keyof typeof places;
let place: Place = "outside";
/**
 * A camera's exposure for the light where it stands, and its white balance. Outside it adapts to the sky's and the
 * sun's or the moon's light as an eye does, short of fully, so that a sunlit white wall shows just short of white and
 * dusk and night darker, and balances half way to white. Inside it exposes a room as a photographer does, its windows
 * short of white, for the share of the sky's light that reaches its walls through its windows, as their AO gives it,
 * and the lamps', and balances most of the way. The original's rooms take the whole sky, as nothing shades them.
 */
const [OUTSIDE, ADAPT, INSIDE, ROOM, LAMPS] = [3, 0.8, 3.5, 0.05, 0.01];
const exposureOf = (daylight: Daylight, at: Place, merged: boolean) => {
  if (at === "outside") return balanced(daylight.outsideColor, 0.5).multiplyScalar(OUTSIDE / daylight.outside ** ADAPT);
  const sky = (merged ? ROOM : 1) * daylight.sky;
  const light = daylight.skyColor.clone().multiplyScalar(sky).add(new Color(LAMP).multiplyScalar(LAMPS));
  return balanced(light, 0.7).multiplyScalar(INSIDE / (sky + LAMPS));
};
/** A white balance for light of `color`, `share` of the way to white, keeping the rest of its warmth or cool. */
const balanced = (color: Color, share: number) => {
  const white = new Color(color.r ** -share, color.g ** -share, color.b ** -share);
  return white.multiplyScalar(1 / luminanceOf(white));
};

try {
  const renderer = new WebGPURenderer({ canvas, device: await bindlessDevice(), trackTimestamp: true });
  await renderer.init();
  // Before a merged material first compiles, which would make them with the default options.
  const textures = bindless(renderer);
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.toneMapping = NeutralToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = PCFShadowMap;

  // The outside, and the rooms, the inside faces of the walls and windows, both lit by the scene's sky through their AO;
  // the rooms with their lamps baked into a light map, and a reflection probe each.
  let started = performance.now();
  const [house, inside] = await Promise.all([
    new CachedMeshLoader().loadAsync({
      source: async () => (await import("./house.ts")).outside({ merge: true }),
      bake: { ao: true },
    }),
    new CachedMeshLoader().loadAsync({
      source: async () => (await import("./house.ts")).rooms({ merge: true }),
      bake: { ao: true },
    }),
  ]);
  const mergedMs = performance.now() - started;
  const merged = new Group().add(house, inside);
  started = performance.now();
  // The scene as it was, for comparison: its lamps live lights, without shadows.
  const original = new Group().add(...(await Promise.all([outside({ merge: false }), rooms({ merge: false })])));
  const originalMs = performance.now() - started;
  scene.add(original, merged);
  const daylight = new Daylight(scene, renderer);
  daylight.set(16);
  /** The sky's irradiance, which the baked view lights its AO by. */
  const sky = uniform(daylight.sky);

  // The house's weathering, shaded again per material from the strength its table kept, for the materials that have it.
  const strength = uniformArray<"float">(
    house.materials.map((material) => Number(material.userData.weather ?? 0)),
    "float",
  ).element(materialId);
  const grime = Fn(() => {
    const tint = vec3(1).toVar();
    If(strength.greaterThan(0), () => {
      tint.assign(weather(strength));
    });
    return vec4(tint, 1);
  })();
  // Each merged draw, with a material showing what was baked alone, as a light grey surface shows it: the lamps' light
  // and the sky's through the AO.
  const draws: { mesh: Mesh; material: MergedMaterial; baked: MeshBasicNodeMaterial }[] = [];
  for (const load of [house, inside] satisfies MergedMesh[]) {
    const { occlusion, irradiance: lamps } = load;
    if (!occlusion || !lamps) throw new Error("the house loaded without baking");
    load.traverse((mesh) => {
      if (!(mesh instanceof Mesh && mesh.material instanceof MergedMaterial)) return;
      const material = mesh.material;
      if (load === house) material.colorNode = material.colorNode.mul(grime);
      const baked = new MeshBasicNodeMaterial({ side: material.side });
      baked.colorNode = vec4(lamps.add(occlusion.mul(sky)).mul(0.6 / Math.PI), material.colorNode.w);
      baked.alphaTestNode = material.alphaTestNode;
      draws.push({ mesh, material, baked });
    });
  }

  // A photograph of the scene, antialiased: exposed, its brightest lamps and windows glowing into their surroundings,
  // as much as a lamp seen up close at most, its corners darkened, then tone mapped.
  const exposure = uniform(new Color());
  const pipeline = new RenderPipeline(renderer);
  const exposed = pass(scene, camera, { samples: 4 }).getTextureNode().mul(exposure);
  const vignette = mix(1, 0.75, smoothstep(0.3, 0.8, uv().sub(0.5).length()));
  pipeline.outputNode = exposed.add(bloom(exposed.min(16), 0.07, 0, 1)).mul(vignette);

  type View = "merged" | "original" | "baked";
  let view: View = "merged";
  /** Show what `view` draws from `place`. */
  const show = () => {
    original.visible = view === "original";
    merged.visible = !original.visible;
    exposure.value = exposureOf(daylight, place, view !== "original");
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

  // Before and after, from each place: the scene drawn into a target as the photograph's pass draws it, without the
  // post-processing both share. three renders a shadow map once per frame and camera, so each frame draws through a
  // camera of its own; draws are counted on a steady frame, after the first.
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
    ["original", "inside"],
    ["merged", "inside"],
  ] as const;
  const look = ([next, from]: (typeof views)[number]) => {
    [view, place] = [next, from];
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
    const result = views.map((_, i) => ({ ...counts[i], gpu: median(times[i].gpu), cpu: median(times[i].cpu) }));
    return { original: { outside: result[0], inside: result[2] }, merged: { outside: result[1], inside: result[3] } };
  };
  /** How long the first frame of `next` takes, which compiles its pipelines and uploads what its load left for it. */
  const firstFrame = async (next: View) => {
    [view, place] = [next, "outside"];
    show();
    const start = performance.now();
    await renderer.compileAsync(scene, camera);
    frame();
    await renderer.readRenderTargetPixelsAsync(target, 0, 0, 1, 1);
    return performance.now() - start;
  };
  go("outside");
  const original0 = await firstFrame("original");
  // The textures three holds beyond the bindless ones, counted from here: the inside's light map, and its reflection
  // probes' cubemaps.
  const held = renderer.info.memory.texturesSize;
  const first = { original: original0, merged: await firstFrame("merged") };
  const results = await measure();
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
  // three uploads each image as RGBA8 with every mip level, a third more.
  const images = new Set<ImageBitmap>();
  original.traverse((node) => {
    if (node instanceof Mesh)
      for (const value of Object.values(node.material)) if (value instanceof Texture && value.image instanceof ImageBitmap) images.add(value.image);
  });
  const ms = (time: number) => `${time.toFixed(2)} ms`;
  const rows = [
    ["", "Original", "Merged"],
    ["Draw calls", fmt(results.original.outside.drawCalls), fmt(results.merged.outside.drawCalls)],
    [
      "Triangles, outside / inside",
      `${fmt(results.original.outside.triangles)} / ${fmt(results.original.inside.triangles)}`,
      `${fmt(results.merged.outside.triangles)} / ${fmt(results.merged.inside.triangles)}`,
    ],
    [
      "GPU, outside / inside",
      `${ms(results.original.outside.gpu)} / ${ms(results.original.inside.gpu)}`,
      `${ms(results.merged.outside.gpu)} / ${ms(results.merged.inside.gpu)}`,
    ],
    [
      "CPU, outside / inside",
      `${ms(results.original.outside.cpu)} / ${ms(results.original.inside.cpu)}`,
      `${ms(results.merged.outside.cpu)} / ${ms(results.merged.inside.cpu)}`,
    ],
    [
      "Texture memory",
      mb([...images].reduce((sum, { width, height }) => sum + (width * height * 16) / 3, 0)),
      mb(textures.byteLength + renderer.info.memory.texturesSize - held),
    ],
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
  status.textContent = `${fmt(results.merged.outside.drawCalls)} draw calls instead of ${fmt(results.original.outside.drawCalls)}`;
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
    if (value === "outside" || value === "inside") go(value);
  })("outside");
  const hour = $("hour");
  if (!(hour instanceof HTMLInputElement)) throw new Error("#hour is not an input");
  const setHour = () => {
    daylight.set(Number(hour.value));
    sky.value = daylight.sky;
    const minutes = Math.round(Number(hour.value) * 60);
    $("hour-value").textContent = `${Math.floor(minutes / 60)}:${String(minutes % 60).padStart(2, "0")}`;
  };
  hour.addEventListener("input", setHour);
  setHour();
  renderer.setAnimationLoop(() => {
    controls.update();
    show();
    pipeline.render();
  });
} catch (error) {
  status.className = "status err";
  status.textContent = `Could not load the house (${error instanceof Error ? error.message : String(error)}).`;
  throw error;
}
