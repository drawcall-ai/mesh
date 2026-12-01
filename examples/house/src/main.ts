import { CachedMeshLoader, MergedMaterial, bindless, bindlessDevice, materialId, type MergedMesh } from "@drawcall/mesh";
import { Fn, If, mix, pass, smoothstep, uniform, uniformArray, uv, vec3, vec4 } from "three/tsl";
import {
  Box3,
  CircleGeometry,
  Color,
  Group,
  HalfFloatType,
  MathUtils,
  Mesh,
  MeshBasicNodeMaterial,
  MeshStandardMaterial,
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
import { floorPlan } from "../public/suburban-house/floorplan.ts";
import { house as variant } from "../public/suburban-house/model.ts";
import { LAMP, LAWN, outside, rooms, weather } from "./house.ts";
import { Daylight } from "./sky.ts";

const $ = (id: string) => {
  const element = document.getElementById(id);
  if (!element) throw new Error(`#${id} is missing`);
  return element;
};
const status = $("status");
const canvas = $("stage");
if (!(canvas instanceof HTMLCanvasElement)) throw new Error("#stage is not a canvas");

const scene = new Scene();
const camera = new PerspectiveCamera(30, 1, 0.1, 380);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
// The rooms from the house's floor plan: the camera inside stands in the living room, looking at its front windows.
const boxes = floorPlan(variant(0).params).rooms.map(({ kind, box }) => ({
  kind,
  box: new Box3(new Vector3(box.x0, box.y0, box.z0), new Vector3(box.x1, box.y1, box.z1)),
}));
const living = boxes.find(({ kind }) => kind === "living")?.box;
if (!living) throw new Error("the house has no living room");
const places = {
  outside: { position: [19, 4.5, 27], target: [-1, 3.6, 0], fov: 40 },
  inside: {
    position: [living.max.x - 0.35, living.min.y + 1.45, living.min.z + 0.35],
    target: [living.min.x + 0.8, living.min.y + 0.9, living.max.z],
    fov: 70,
  },
};
type Place = keyof typeof places;
type View = "merged" | "original" | "baked";

/**
 * A photograph's exposure and white balance for `light`: brighter for dimmer light, short of fully, as an eye adapts,
 * so that dusk and night read darker than noon, and balanced part way to white.
 */
const luma = ({ r, g, b }: Color) => 0.2126 * r + 0.7152 * g + 0.0722 * b;
const exposureFor = (light: Color) => {
  const white = new Color(light.r ** -0.4, light.g ** -0.4, light.b ** -0.4);
  return white.multiplyScalar(1.9 / luma(white) / luma(light) ** 0.7);
};
/**
 * The light in a room as a photograph meters it, a quarter of it, to expose a room brighter than the garden: of the
 * share of the sky its windows let in through its AO, 5 %, and of its lamps'. The original's rooms take the whole sky,
 * as nothing shades them.
 */
const roomLight = (sky: Color, view: View) =>
  sky
    .clone()
    .multiplyScalar(view === "original" ? 1 : 0.0125)
    .add(new Color(LAMP).multiplyScalar(0.0025));

try {
  const renderer = new WebGPURenderer({ canvas, device: await bindlessDevice() });
  await renderer.init();
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.toneMapping = NeutralToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = PCFShadowMap;

  // The merged meshes, below the base the page is served at, such as /mesh/house/ on GitHub Pages.
  const basePath = `${import.meta.env.BASE_URL}_cache/`;

  // The outside, and the rooms, the inside faces of the walls and windows, both lit by the scene's sky through their AO;
  // the rooms with their lamps baked into a light map, and a reflection probe each.
  let started = performance.now();
  const [house, inside] = await Promise.all([
    new CachedMeshLoader(undefined, { basePath }).loadAsync({
      source: async () => (await import("./house.ts")).outside({ merge: true }),
      bake: { ao: true },
    }),
    new CachedMeshLoader(undefined, { basePath }).loadAsync({
      source: async () => (await import("./house.ts")).rooms({ merge: true }),
      bake: { ao: true },
    }),
  ]);
  const loaded = { merged: performance.now() - started, original: 0 };
  const merged = new Group().add(house, inside);
  started = performance.now();
  // The scene as it was, for comparison: its lamps live lights, without shadows.
  const original = new Group().add(...(await Promise.all([outside({ merge: false }), rooms({ merge: false })])));
  loaded.original = performance.now() - started;
  // The fields beyond the garden's lawn, fading into the haze, which the merged and the original views share.
  const fields = new Mesh(new CircleGeometry(400, 64).rotateX(-Math.PI / 2), new MeshStandardMaterial({ color: LAWN, roughness: 1 }));
  fields.position.y = -0.02;
  fields.receiveShadow = true;
  scene.add(original, merged, fields);
  const daylight = new Daylight(scene, renderer);
  /** The sky's irradiance, which the baked view lights its AO by. */
  const sky = uniform(0);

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

  // A photograph of the scene, antialiased: exposed for where the camera is, its brightest lamps and windows glowing
  // into their surroundings, as much as a lamp seen up close at most, its corners darkened, then tone mapped.
  const exposure = uniform(new Color());
  const pipeline = new RenderPipeline(renderer);
  const exposed = pass(scene, camera, { samples: 4 }).getTextureNode().mul(exposure);
  const vignette = mix(1, 0.75, smoothstep(0.3, 0.8, uv().sub(0.5).length()));
  pipeline.outputNode = exposed.add(bloom(exposed.min(16), 0.07, 0, 1)).mul(vignette);

  let view: View = "merged";
  /** Expose for the light where the camera is: a room's inside it, the garden's outside, eased over the 40 cm of its walls. */
  const expose = () => {
    const near = Math.min(...boxes.map(({ box }) => box.distanceToPoint(camera.position)));
    const inside = 1 - MathUtils.smoothstep(near, 0, 0.4);
    exposure.value.lerpColors(exposureFor(daylight.sky.clone().add(daylight.sunlight)), exposureFor(roomLight(daylight.sky, view)), inside);
  };
  controls.addEventListener("change", expose);
  const show = (next: View) => {
    view = next;
    original.visible = view === "original";
    merged.visible = !original.visible;
    fields.visible = view !== "baked";
    for (const { mesh, material, baked } of draws) {
      mesh.material = view === "baked" ? baked : material;
      // The depth a merged material draws first, which the baked view's material would not match to the bit.
      for (const depth of mesh.children) depth.visible = view !== "baked";
    }
    expose();
  };
  const go = (place: Place) => {
    const { position, target, fov } = places[place];
    camera.position.fromArray(position);
    controls.target.fromArray(target);
    camera.fov = fov;
    camera.updateProjectionMatrix();
    controls.update();
  };
  const setHour = (hour: number) => {
    daylight.set(hour);
    sky.value = luma(daylight.sky);
    expose();
    const minutes = Math.round(hour * 60);
    $("hour-value").textContent = `${Math.floor(minutes / 60)}:${String(minutes % 60).padStart(2, "0")}`;
  };
  const resize = () => {
    const { width, height } = canvas.getBoundingClientRect();
    renderer.setSize(width, height, false);
    camera.aspect = width / Math.max(1, height);
    camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(canvas);
  resize();
  const hour = $("hour");
  if (!(hour instanceof HTMLInputElement)) throw new Error("#hour is not an input");
  setHour(Number(hour.value));

  // Before and after, outside and in the living room: draw calls, CPU time per frame, memory, and the time to load and
  // draw the first frame. Each frame draws into a target without the post-processing both share, through a camera of
  // its own, as three renders a shadow map once per frame and camera.
  const target = new RenderTarget(canvas.width, canvas.height, { type: HalfFloatType, samples: 4 });
  const frames = (count: number) => {
    renderer.setRenderTarget(target);
    for (let i = 0; i < count; i++) renderer.render(scene, camera.clone());
    renderer.setRenderTarget(null);
  };
  const finished = () => renderer.readRenderTargetPixelsAsync(target, 0, 0, 1, 1);
  const first = async (next: View) => {
    show(next);
    const start = performance.now();
    await renderer.compileAsync(scene, camera);
    frames(1);
    await finished();
    return performance.now() - start;
  };
  go("outside");
  const firstFrame = { original: await first("original"), merged: 0 };
  // The textures three holds beyond the bindless ones, from here: the rooms' light map and their probes' cubemaps.
  const held = renderer.info.memory.texturesSize;
  firstFrame.merged = await first("merged");
  const looks = (["original", "merged"] as const).flatMap((view) => (["outside", "inside"] as const).map((place) => ({ view, place })));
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
    ["Draw calls, outside / inside", `${calls[0]} / ${calls[1]}`, `${calls[2]} / ${calls[3]}`],
    ["CPU per frame", `${ms(cpu[0])} / ${ms(cpu[1])}`, `${ms(cpu[2])} / ${ms(cpu[3])}`],
    ["Texture memory", mb(memory(original).textures), mb(bindless(renderer).byteLength + renderer.info.memory.texturesSize - held)],
    ["Geometry memory", mb(memory(original).geometry), mb(memory(merged).geometry)],
    ["Load + first frame", ...(["original", "merged"] as const).map((view) => `${Math.round(loaded[view])} + ${Math.round(firstFrame[view])} ms`)],
  ];
  $("stats").innerHTML = rows
    .map((row, i) => `<tr>${row.map((cell, c) => `<td class="${c ? "num" : ""}${i ? "" : " head"}">${cell}</td>`).join("")}</tr>`)
    .join("");
  status.textContent = `${calls[2]} draw calls instead of ${calls[0]}`;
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
  choose("camera", go, ["outside", "inside"]);
  hour.addEventListener("input", () => setHour(Number(hour.value)));
  renderer.setAnimationLoop(() => {
    controls.update();
    pipeline.render();
  });
} catch (error) {
  status.className = "status err";
  status.textContent = `Could not load the house (${error instanceof Error ? error.message : String(error)}).`;
  throw error;
}
