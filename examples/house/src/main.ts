import { CachedMeshLoader, MergedMaterial, bindless, bindlessDevice, materialId, type MergedMesh } from "@drawcall/mesh";
import { Headset } from "@drawcall/mesh-example-headset";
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
import { floorPlan } from "@drawcall/mesh-example-suburban-house/floorplan.ts";
import { houseParams } from "@drawcall/mesh-example-suburban-house/params.ts";
import { LAMP, LAWN, outside, rooms, weather } from "./house.ts";
import { Daylight } from "./sky.ts";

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
const camera = new PerspectiveCamera(30, 1, 0.1, 380);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
// The rooms from the house's floor plan: the camera inside stands in the living room, looking at its front windows.
const boxes = floorPlan(houseParams(0)).rooms.map(({ kind, box }) => ({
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
  const renderer = new WebGPURenderer({ canvas, device: await bindlessDevice({ xrCompatible: true }) });
  renderer.xr.enabled = true;
  await renderer.init();
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.toneMapping = NeutralToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = PCFShadowMap;

  // The merged meshes, below the base the page is served at, such as /mesh/house/ on GitHub Pages.
  const basePath = `${import.meta.env.BASE_URL}_cache/`;

  // The outside, and the rooms, the inside faces of the walls and windows, both lit by the scene's sky through their AO;
  // the rooms with their lamps baked into a light map, and a reflection probe each.
  const started = performance.now();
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
  // The scene as it was, for comparison, loaded when first shown: its lamps live lights, without shadows.
  const original = new Group();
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
  // into their surroundings, as much as a lamp seen up close at most, its corners darkened, then tone mapped. In a
  // headset, exposed and tone mapped alone.
  const exposure = uniform(new Color());
  const pipeline = new RenderPipeline(renderer);
  const exposed = pass(scene, camera, { samples: 4 }).getTextureNode().mul(exposure);
  const vignette = mix(1, 0.75, smoothstep(0.3, 0.8, uv().sub(0.5).length()));
  pipeline.outputNode = exposed.add(bloom(exposed.min(16), 0.07, 0, 1)).mul(vignette);
  const headset = await Headset.find(renderer, exposure.rgb, fail("show the scene in VR"));

  let view: View = "merged";
  /** The exposures for the garden's light and a room's, at the hour and for the view shown. */
  const exposures = { outside: new Color(), inside: new Color() };
  const meter = () => {
    exposures.outside.copy(exposureFor(daylight.sky.clone().add(daylight.sunlight)));
    exposures.inside.copy(exposureFor(roomLight(daylight.sky, view)));
  };
  /** Expose for the light at `at`: a room's inside it, the garden's outside, eased over the 40 cm of its walls. */
  const expose = (at: Vector3) => {
    let near = Infinity;
    for (const { box } of boxes) near = Math.min(near, box.distanceToPoint(at));
    exposure.value.lerpColors(exposures.outside, exposures.inside, 1 - MathUtils.smoothstep(near, 0, 0.4));
  };
  const show = (next: View) => {
    // The merged scene stands in while the original loads.
    view = next === "original" && original.children.length === 0 ? "merged" : next;
    original.visible = view === "original";
    merged.visible = !original.visible;
    fields.visible = view !== "baked";
    for (const { mesh, material, baked } of draws) mesh.material = view === "baked" ? baked : material;
    daylight.sun.shadow.needsUpdate = true;
    meter();
  };
  const place = (viewer: PerspectiveCamera, name: Place) => {
    const { position, target, fov } = places[name];
    viewer.position.fromArray(position);
    viewer.lookAt(new Vector3().fromArray(target));
    viewer.fov = fov;
    viewer.updateProjectionMatrix();
  };
  const go = (name: Place) => {
    place(camera, name);
    controls.target.fromArray(places[name].target);
    controls.update();
  };
  const setHour = (hour: number) => {
    daylight.set(hour);
    sky.value = luma(daylight.sky);
    meter();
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
  // draw the first frame, the original's once it is shown. Each frame draws into a target without the post-processing
  // both share, through a camera of the measurements' own.
  const bench = camera.clone();
  const target = new RenderTarget(canvas.width, canvas.height, { type: HalfFloatType, samples: 4 });
  const frames = (count: number) => {
    renderer.setRenderTarget(target);
    for (let i = 0; i < count; i++) renderer.render(scene, bench);
    renderer.setRenderTarget(null);
  };
  const finished = () => renderer.readRenderTargetPixelsAsync(target, 0, 0, 1, 1);
  /** The time to compile and draw the first frame of `next`, from outside. */
  const first = async (next: View) => {
    target.setSize(canvas.width, canvas.height);
    bench.aspect = camera.aspect;
    show(next);
    place(bench, "outside");
    const start = performance.now();
    renderer.setRenderTarget(target);
    try {
      await renderer.compileAsync(scene, bench);
    } finally {
      renderer.setRenderTarget(null);
    }
    frames(1);
    await finished();
    return performance.now() - start;
  };
  // The textures three holds beyond the bindless ones, from a frame without the house: the sky's and the sun's shadow
  // map, which the merged scene's first frame would otherwise make.
  place(bench, "outside");
  merged.visible = false;
  frames(1);
  await finished();
  const held = renderer.info.memory.texturesSize;
  const firstFrame = { merged: await first("merged"), original: 0 };
  // The rooms' light map and their probes' cubemaps.
  const lit = renderer.info.memory.texturesSize - held;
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
  /** Measures the views loaded, taking turns, and fills the table; the original's column waits for it to be shown. */
  const measure = async () => {
    const views = original.children.length > 0 ? (["original", "merged"] as const) : (["merged"] as const);
    const looks = views.flatMap((view) => (["outside", "inside"] as const).map((name) => ({ view, name })));
    const look = ({ view, name }: (typeof looks)[number]) => {
      show(view);
      place(bench, name);
    };
    const calls = looks.map((next) => {
      look(next);
      renderer.render(scene, bench);
      renderer.info.reset();
      renderer.render(scene, bench);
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
    // Its memory freed until the next measurement, which allocates it again.
    target.dispose();
    const labels = ["Draw calls, outside / inside", "CPU per frame", "Texture memory", "Geometry memory", "Load + first frame"];
    /** The table's column for `view`, dashes before it is loaded. */
    const column = (view: "original" | "merged") => {
      const at = looks.flatMap((next, i) => (next.view === view ? [i] : []));
      if (at.length === 0) return labels.map(() => "—");
      const [root, textures] = view === "merged" ? [merged, bindless(renderer).byteLength + lit] : [original, memory(original).textures];
      return [
        at.map((i) => calls[i]).join(" / "),
        at.map((i) => ms(runs[i].sort((a, b) => a - b)[4])).join(" / "),
        mb(textures),
        mb(memory(root).geometry),
        `${Math.round(loaded[view])} + ${Math.round(firstFrame[view])} ms`,
      ];
    };
    const columns = [column("original"), column("merged")];
    const rows = [["", "Original", "Merged"], ...labels.map((label, row) => [label, ...columns.map((cells) => cells[row])])];
    $("stats").innerHTML = rows
      .map((row, i) => `<tr>${row.map((cell, c) => `<td class="${c ? "num" : ""}${i ? "" : " head"}">${cell}</td>`).join("")}</tr>`)
      .join("");
    const drawn = (view: "original" | "merged") => calls[looks.findIndex((next) => next.view === view)];
    report(views.length > 1 ? `${drawn("merged")} draw calls instead of ${drawn("original")}` : `${drawn("merged")} draw calls`);
  };
  await measure();

  /** The view the controls show, which the measurements, while they run, leave for the views they measure. */
  let chosen: View = "merged";
  /** While the original is measured, the page draws nothing, as its frames would be timed with the measurements'. */
  let measuring = false;
  /** Whether the original is loading or loaded, which a failure to load or measure it clears for another try. */
  let requested = false;
  const vr = $("vr");
  if (!(vr instanceof HTMLButtonElement)) throw new Error("#vr is not a button");
  /**
   * Loads and measures the original, the headset and the hour waiting meanwhile, as the headset's frames would wait for
   * the measurements and a new hour would redraw the shadows inside them.
   */
  const loadOriginal = async () => {
    requested = true;
    report("Loading the original…");
    vr.disabled = hour.disabled = true;
    try {
      if (original.children.length === 0) {
        const start = performance.now();
        original.add(...(await Promise.all([outside({ merge: false }), rooms({ merge: false })])));
        loaded.original = performance.now() - start;
      }
      measuring = true;
      firstFrame.original = await first("original");
      await measure();
    } catch (error) {
      requested = false;
      throw error;
    } finally {
      measuring = false;
      vr.disabled = hour.disabled = false;
      show(chosen);
    }
  };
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
  choose(
    "show",
    (next: View) => {
      chosen = next;
      if (!measuring) show(next);
      if (next === "original" && !requested) loadOriginal().catch(fail("load the original"));
    },
    ["merged", "original", "baked"],
  );
  choose("camera", go, ["outside", "inside"]);
  hour.addEventListener("input", () => setHour(Number(hour.value)));
  $("headset").hidden = !headset;
  vr.addEventListener("click", () => headset?.enter(camera).catch(fail("enter VR")));
  const head = new Vector3();
  renderer.setAnimationLoop(() => {
    if (measuring) return;
    if (headset?.presenting) {
      expose(headset.camera.getWorldPosition(head));
      headset.render(scene);
      return;
    }
    controls.update();
    expose(camera.position);
    pipeline.render();
  });
} catch (error) {
  fail("load the house")(error);
  throw error;
}
