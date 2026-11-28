import { CachedMeshLoader, MergedMaterial, bindless, bindlessDevice, materialId, type MergedMesh } from "@drawcall/mesh";
import { Fn, If, uniformArray, vec3, vec4 } from "three/tsl";
import {
  ACESFilmicToneMapping,
  Color,
  DirectionalLight,
  Group,
  HalfFloatType,
  HemisphereLight,
  Mesh,
  MeshBasicNodeMaterial,
  NoToneMapping,
  PCFShadowMap,
  PMREMGenerator,
  PerspectiveCamera,
  PointLight,
  RenderTarget,
  Scene,
  Texture,
  WebGPURenderer,
  type BufferGeometry,
  type Object3D,
} from "three/webgpu";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { floorPlan } from "../public/suburban-house/floorplan.ts";
import { house as variant } from "../public/suburban-house/model.ts";
import { SKY, outside, rooms, weather } from "./house.ts";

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
  outside: { position: [20.62, 18.17, 29.56], target: [0.08, 5.14, 0.23], fov: 30 },
  inside: { position: [living.x1 - 0.35, living.y0 + 1.45, living.z0 + 0.35], target: [living.x0 + 0.8, living.y0 + 0.9, living.z1], fov: 70 },
};
/** The exposure of each place for the merged and the original scene, as the light there sets it. */
const exposures = { outside: { merged: 1, original: 1 }, inside: { merged: 1, original: 1 } };
type Place = keyof typeof places;
let place: Place = "outside";

const sun = new DirectionalLight();
sun.castShadow = true;
sun.shadow.mapSize.set(4096, 4096);
Object.assign(sun.shadow.camera, { left: -19, right: 19, top: 19, bottom: -19, near: 1, far: 70 });
/**
 * The sky's light by day, and by night, moonlit, blue at about the same luminance, which the sky's intensity dims; and
 * the ground's, dark blue by night.
 */
const [skyColor, moonColor] = [new Color("#dbe6f5"), new Color().setRGB(0.58, 0.78, 1.3)];
const [groundColor, nightGround] = [new Color("#5b5140"), new Color("#1a2238")];
const sky = new HemisphereLight(skyColor, groundColor);
scene.add(sun, sky);

try {
  const renderer = new WebGPURenderer({ canvas, antialias: true, device: await bindlessDevice(), trackTimestamp: true });
  await renderer.init();
  // Before a merged material first compiles, which would make them with the default options.
  const textures = bindless(renderer);
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = PCFShadowMap;
  scene.environment = new PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;

  // The outside with AO; the rooms, the inside faces of the walls and windows, with the sky's light and the lamps.
  let started = performance.now();
  const [house, inside] = await Promise.all([
    new CachedMeshLoader().loadAsync({
      source: async () => (await import("./house.ts")).outside({ merge: true }),
      bake: { outside: true },
    }),
    new CachedMeshLoader().loadAsync({
      source: async () => (await import("./house.ts")).rooms({ merge: true }),
      bake: { inside: true },
    }),
  ]);
  const mergedMs = performance.now() - started;
  // Each room reflects itself, captured at eye height away from its lamp, which hangs over the room's centre.
  const reflections = inside.reflect(
    plan.rooms.map(({ box }) => ({
      box: [box.x0, box.y0, box.z0, box.x1, box.y1, box.z1],
      position: [box.x0 + 0.25 * (box.x1 - box.x0), Math.min(box.y0 + 1.5, box.y1 - 0.3), box.z0 + 0.25 * (box.z1 - box.z0)],
    })),
  );
  const merged = new Group().add(house, inside);
  started = performance.now();
  // The scene as it was, for comparison: its lamps live lights, without shadows.
  const original = new Group().add(...(await Promise.all([outside({ merge: false }), rooms({ merge: false })])));
  const originalMs = performance.now() - started;
  const lamps: PointLight[] = [];
  original.traverse((node) => node instanceof PointLight && lamps.push(node));
  const lampIntensity = lamps[0]?.intensity ?? 0;
  scene.add(original, merged);
  let lampShare = 1;
  // The light on a room's walls: about 5 % of the sky's irradiance gets in through the windows, and a lamp gives its
  // candela over the square of the 2 m to them. The exposure renders this much light as a well-lit room.
  const [skyShare, lampDistance, wellLit] = [0.052, 2, 1.875];
  // The sky's and the sun's light at noon, which the exposure outside renders as it is: the sun near the sky.
  const noon = { sky: SKY, sun: 0.9 * SKY };
  /**
   * The exposures, adapted to the light where the eye stands from what they are at noon, part of the way, as auto
   * exposure does, so that dusk and night look darker, and indoors at most as for a room under its lamp. The original's rooms
   * take the whole sky, as nothing shades them.
   */
  let sunHeight = 1;
  const adapt = () => {
    const [lamp, lit] = [lampIntensity / lampDistance ** 2, (lampShare * lampIntensity) / lampDistance ** 2];
    const adapted = (light: number, atNoon: number, exposure = wellLit / atNoon) => exposure * (atNoon / light) ** 0.7;
    exposures.inside.merged = adapted(Math.max(sky.intensity * skyShare + lit, lamp), noon.sky * skyShare);
    exposures.inside.original = adapted(Math.max(sky.intensity + lit, lamp), noon.sky);
    // Outside, the light on the ground: the sky's, and the sun's by its height.
    exposures.outside.merged = exposures.outside.original = adapted(sky.intensity + sun.intensity * Math.max(0, sunHeight), noon.sky + noon.sun, 1);
  };

  /**
   * The sun and sky at `hour`, rising in the east at 6 and setting in the west at 21, and the inside's sky light: the
   * sky dims as the sun sinks, to 4 % at sunset, then through civil twilight, the sun 6° below the horizon, a hundred
   * times more, to a moonlit night's lux or so.
   */
  const daylight = (hour: number) => {
    const turn = ((hour - 6) / 15) * Math.PI;
    const height = (sunHeight = Math.sin(turn));
    const up = Math.max(0, height);
    const degrees = (angle: number) => Math.sin((angle * Math.PI) / 180);
    // Its shadows from at least 9.5° up, which the shadow camera frames.
    sun.position.set(-Math.cos(turn) * 22, 4 + up * 24, 9 + up * 4);
    // A low sun turns orange and fades over its last 5°, its disc setting about 0.8° below the horizon, as the air bends
    // its light. The sky round it warms just above the horizon, but not its light, which keeps shadows cool, and turns
    // to moonlight once the sun is 6° below the horizon, blue all the way.
    sun.color.copy(new Color("#ffb070").lerp(new Color("white"), Math.min(1, up * 2.5)));
    const setting = Math.min(1, Math.max(0, (height - degrees(-0.8)) / (degrees(5) - degrees(-0.8))));
    sun.intensity = noon.sun * setting * setting * (3 - 2 * setting);
    const twilight = degrees(6);
    const warm = Math.max(0, 1 - Math.abs(height - degrees(3.5)) / degrees(3.5));
    const night = Math.min(1, Math.max(0, -height / twilight));
    sky.color.copy(skyColor).lerp(moonColor, night);
    sky.groundColor.copy(groundColor).lerp(nightGround, night);
    // About 0.7 lux of moonlight, of the noon sky's 10 000.
    const moonlight = 0.00007;
    const day = Math.max(moonlight, height > 0 ? Math.min(1, 0.04 + 1.5 * height) : 0.04 * 100 ** (height / twilight));
    sky.intensity = noon.sky * day;
    scene.environmentIntensity = 0.8 * day;
    // The sky as bright as its light, which the exposure indoors at night would otherwise blow out.
    scene.background = new Color("#c9d6e3").lerp(new Color("#e8b48c"), warm).lerp(moonColor, night).multiplyScalar(day);
    inside.skyLight.value.copy(sky.color).multiplyScalar(sky.intensity);
    adapt();
    reflections.update();
  };
  /** The lamps at `share` of their brightness, baked or live. */
  const dim = (share: number) => {
    inside.lampIntensity.value = lampShare = share;
    for (const lamp of lamps) [lamp.intensity, lamp.visible] = [lampIntensity * share, share > 0];
    adapt();
    reflections.update();
  };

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
  // Each merged draw, with a material showing what was baked alone: AO outside, the sky light inside, which is far
  // dimmer, as linear light, which the screen brightens.
  const draws: { mesh: Mesh; material: MergedMaterial; baked: MeshBasicNodeMaterial }[] = [];
  for (const load of [house, inside] satisfies MergedMesh[]) {
    const { occlusion } = load;
    if (!occlusion) throw new Error("the house loaded without baking");
    load.traverse((mesh) => {
      if (!(mesh instanceof Mesh && mesh.material instanceof MergedMaterial)) return;
      const material = mesh.material;
      if (load === house) material.colorNode = material.colorNode.mul(grime);
      const baked = new MeshBasicNodeMaterial({ side: material.side });
      baked.colorNode = vec4(vec3(load === inside ? occlusion : occlusion.pow(2.2)), material.colorNode.w);
      baked.alphaTestNode = material.alphaTestNode;
      draws.push({ mesh, material, baked });
    });
  }

  type View = "merged" | "original" | "baked";
  let view: View = "merged";
  /** Show what `view` draws from `place`. */
  const show = () => {
    original.visible = view === "original";
    merged.visible = !original.visible;
    renderer.toneMapping = view === "baked" ? NoToneMapping : ACESFilmicToneMapping;
    renderer.toneMappingExposure = view === "baked" ? 1 : exposures[place][view === "original" ? "original" : "merged"];
    for (const { mesh, material, baked } of draws) mesh.material = view === "baked" ? baked : material;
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

  // Before and after, by day with the lamps on, from each place: three renders a shadow map once per frame and camera,
  // so each frame draws through a camera of its own; draws are counted on a steady frame, after the first and after
  // the reflections are captured.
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
  daylight(11);
  dim(1);
  go("outside");
  const original0 = await firstFrame("original");
  // The textures three holds beyond the bindless ones, counted from here: the inside's light map, and the reflections'
  // cubemaps and their PMREMs.
  const held = renderer.info.memory.texturesSize;
  const first = { original: original0, merged: await firstFrame("merged") };
  const results = await measure();
  const geometryBytes = (object: Object3D) => {
    const geometries = new Set<BufferGeometry>();
    object.traverse((node) => node instanceof Mesh && geometries.add(node.geometry));
    return [...geometries].reduce(
      (sum, geometry) => sum + [...Object.values(geometry.attributes), geometry.index].reduce((bytes, a) => bytes + (a?.array.byteLength ?? 0), 0),
      0,
    );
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
  const slider = (id: string, apply: (value: number) => string) => {
    const input = $(id);
    if (!(input instanceof HTMLInputElement)) throw new Error(`#${id} is not an input`);
    const update = () => ($(`${id}-value`).textContent = apply(Number(input.value)));
    input.addEventListener("input", update);
    update();
  };
  slider("hour", (hour) => {
    daylight(hour);
    return `${Math.floor(hour)}:${String(Math.round((hour % 1) * 60)).padStart(2, "0")}`;
  });
  slider("lamps", (share) => {
    dim(share);
    return share ? `${Math.round(share * 100)} %` : "off";
  });
  renderer.setAnimationLoop(() => {
    controls.update();
    show();
    renderer.render(scene, camera);
  });
} catch (error) {
  status.className = "status err";
  status.textContent = `Could not load the house (${error instanceof Error ? error.message : String(error)}).`;
  throw error;
}
