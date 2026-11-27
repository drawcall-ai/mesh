import { CachedMeshLoader, MergedMaterial, bindless, bindlessDevice, materialId, type MergedMesh } from "@drawcall/mesh";
import { Fn, If, abs, sRGBTransferOETF, screenUV, texture, uniformArray, vec3, vec4 } from "three/tsl";
import {
  ACESFilmicToneMapping,
  Color,
  DataUtils,
  Group,
  DirectionalLight,
  HalfFloatType,
  HemisphereLight,
  Mesh,
  MeshBasicNodeMaterial,
  NodeMaterial,
  NoToneMapping,
  PCFShadowMap,
  PMREMGenerator,
  PerspectiveCamera,
  PointLight,
  QuadMesh,
  RenderTarget,
  Scene,
  Texture,
  Vector2,
  WebGPURenderer,
  type BufferGeometry,
  type Node,
  type Object3D,
} from "three/webgpu";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { outside, rooms, weather } from "./house.ts";
import { floorPlan } from "../public/suburban-house/floorplan.ts";
import { house as variant } from "../public/suburban-house/model.ts";

const $ = (id: string) => {
  const element = document.getElementById(id);
  if (!element) throw new Error(`#${id} is missing`);
  return element;
};
const status = $("status");
const canvas = $("stage");
if (!(canvas instanceof HTMLCanvasElement)) throw new Error("#stage is not a canvas");

// ?tables=0 samples through texture arrays even where the browser has WebGPU resource tables.
const tables = new URLSearchParams(location.search).get("tables") !== "0";

const scene = new Scene();
const camera = new PerspectiveCamera(30, 1, 0.1, 380);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.49;
// The living room, from its back corner toward its front windows, seen as an eye adapted to a room.
const living = floorPlan(variant(0).params).rooms.find((room) => room.kind === "living")?.box;
if (!living) throw new Error("the house has no living room");
type Place = "outside" | "inside";
const places: Record<Place, { position: number[]; target: number[]; fov: number; exposure: number }> = {
  outside: { position: [20.62, 18.17, 29.56], target: [0.08, 5.14, 0.23], fov: 30, exposure: 1 },
  inside: {
    position: [living.x1 - 0.35, living.y0 + 1.45, living.z0 + 0.35],
    target: [living.x0 + 0.8, living.y0 + 0.9, living.z1],
    fov: 70,
    exposure: 15,
  },
};
let place: Place = "outside";
const go = (next: Place) => {
  place = next;
  const { position, target, fov } = places[place];
  camera.position.fromArray(position);
  controls.target.fromArray(target);
  camera.fov = fov;
  camera.updateProjectionMatrix();
  controls.update();
};
go("outside");
const sun = new DirectionalLight("white", 2.2);
sun.castShadow = true;
sun.shadow.mapSize.set(4096, 4096);
Object.assign(sun.shadow.camera, { left: -19, right: 19, top: 19, bottom: -19, near: 1, far: 70 });
// Sky and bounce light strong enough beside the sun for AO, which darkens only them, to read.
const sky = new HemisphereLight("#dbe6f5", "#5b5140", 2.4);
scene.add(sun, sky);
/** The sun and sky at `hour`: rising in the east at 6, setting in the west at 21, low sun warmer and dimmer. */
const daylight = (hour: number) => {
  const turn = ((hour - 6) / 15) * Math.PI;
  const height = Math.sin(turn);
  const up = Math.max(0, height);
  sun.position.set(-Math.cos(turn) * 22, 4 + up * 24, 9 + up * 4);
  const warm = new Color("#ffb070").lerp(new Color("white"), Math.min(1, up * 2.5));
  sun.color.copy(warm);
  sun.intensity = 2.2 * Math.min(1, up * 4);
  const day = 0.05 + 0.95 * Math.min(1, up * 3);
  sky.intensity = 2.4 * day;
  // The environment, the outside's image-based light, dims with the sky.
  scene.environmentIntensity = 0.8 * day;
  scene.background = new Color("#3a4560").lerp(new Color("#c9d6e3"), Math.min(1, up * 3));
};

const fmt = (n: number) => n.toLocaleString("en-US");
const mb = (bytes: number) => `${(bytes / 2 ** 20).toFixed(1)} MB`;

try {
  // Timestamp queries time each frame on the GPU, where the device has them.
  const renderer = new WebGPURenderer({ canvas, antialias: true, device: await bindlessDevice(), trackTimestamp: true });
  await renderer.init();
  // Before a merged material first compiles, which would make them with the default options.
  const textures = bindless(renderer, { tables });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.toneMapping = ACESFilmicToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = PCFShadowMap;
  // Image-based light, as a scene's environment, which merged materials take as their sources did.
  scene.environment = new PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.8;

  // The outside with AO within a metre, the rooms as an interior: AO out through their windows, their lamps baked.
  let started = performance.now();
  const [house, inside] = await Promise.all([
    new CachedMeshLoader().loadAsync({
      source: async () => {
        const { outside } = await import("./house.ts");
        return outside({ merge: true });
      },
      ao: true,
    }),
    new CachedMeshLoader().loadAsync({
      source: async () => {
        const { rooms } = await import("./house.ts");
        return rooms({ merge: true });
      },
      // Reflections captured in the living room, lined up with its walls.
      // Reflections captured in the rooms seen most, each box a room's from the floor plan; the rest reflect the nearest.
      interior: {
        reflections: [
          { box: [-4.68, 0.5, 0.06, -1.62, 3.13, 4.29] },
          { box: [-4.68, 0.5, -4.29, -1.62, 3.13, -0.06] },
          { box: [1.62, 0.5, 0.06, 4.68, 3.13, 4.29] },
          { box: [1.62, 0.5, -4.29, 4.68, 3.13, -0.06] },
          { box: [-1.5, 0.5, -4.29, 1.5, 6.01, 4.29] },
          { box: [-4.68, 3.38, 0.06, -1.62, 6.01, 4.29] },
          { box: [-4.68, 3.38, -4.29, -1.62, 6.01, -0.06] },
          { box: [1.62, 3.38, 0.06, 4.68, 6.01, 4.29] },
        ],
      },
    }),
  ]);
  const merged = new Group().add(house, inside);
  const loads: MergedMesh[] = [house, inside];
  const mergedMs = performance.now() - started;
  started = performance.now();
  // The original draws the lamps as lights of their own, without shadows.
  const original = new Group().add(...(await Promise.all([outside({ merge: false }), rooms({ merge: false })])));
  const originalMs = performance.now() - started;
  const lamps: PointLight[] = [];
  original.traverse((node) => {
    if (node instanceof PointLight) lamps.push(node);
  });
  const lampIntensity = lamps[0]?.intensity ?? 0;
  /** The lamps at `share` of their brightness, baked or live. */
  const dim = (share: number) => {
    inside.lampIntensity.value = share;
    for (const lamp of lamps) {
      lamp.intensity = lampIntensity * share;
      lamp.visible = share > 0;
    }
  };

  // The weathering the house shades with nodes, shaded again per material from the strength the table kept, and only
  // for materials that have it, whose fragments alone take the branch. Those still pay for the noise in full, about a
  // third of a frame of the merged house.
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
  // Each merged draw, with the material that shows its AO alone: unlit and shown without tone mapping, cut out and sided
  // as the draw is. Outside, its values show about as they are; inside, far smaller, as linear light, which the screen
  // brightens.
  const draws: { mesh: Mesh; material: MergedMaterial; aoOnly: MeshBasicNodeMaterial }[] = [];
  for (const load of loads) {
    const { occlusion } = load;
    if (!occlusion) throw new Error("the house loaded without AO");
    load.traverse((mesh) => {
      if (!(mesh instanceof Mesh && mesh.material instanceof MergedMaterial)) return;
      const material = mesh.material;
      if (load === house) material.colorNode = material.colorNode.mul(grime);
      const aoOnly = new MeshBasicNodeMaterial({ side: material.side });
      aoOnly.colorNode = vec4(vec3(load === inside ? occlusion : occlusion.pow(2.2)), material.colorNode.w);
      aoOnly.alphaTestNode = material.alphaTestNode;
      draws.push({ mesh, material, aoOnly });
    });
  }
  scene.add(original, merged);

  type View = "ao" | "merged" | "original" | "occlusion" | "difference";
  /** Show what `view` draws, the original or the merged house, with AO or without. */
  const show = (view: View) => {
    original.visible = view === "original";
    merged.visible = !original.visible;
    for (const load of loads) load.aoIntensity.value = view === "ao" || view === "occlusion" ? 1 : 0;
    renderer.toneMapping = view === "occlusion" ? NoToneMapping : ACESFilmicToneMapping;
    renderer.toneMappingExposure = view === "occlusion" ? 1 : places[place].exposure;
    // The AO view shows the draws that sample the AO map, alone.
    for (const { mesh, material, aoOnly } of draws) mesh.material = view === "occlusion" ? aoOnly : material;
    for (const load of loads)
      for (const child of load.children) child.visible = view !== "occlusion" || (child instanceof Mesh && child.geometry.hasAttribute("bakedUv"));
  };
  // three renders a shadow map once per frame and camera: drawn in the same frame, the merged house is drawn through a
  // copy of the camera, so that it casts shadows of its own.
  const twin = camera.clone();
  const viewOf = (view: View) => (view === "original" ? camera : twin.copy(camera));
  /** Draw calls and triangles of a frame of `view`, its shadow pass included, through a camera of its own, for which three renders it anew. */
  const measure = (view: View) => {
    show(view);
    renderer.info.reset();
    renderer.render(scene, viewOf(view).clone());
    return { ...renderer.info.render };
  };

  // Both drawn to linear targets and compared as sRGB bytes, without tone mapping.
  const targets = [new RenderTarget(1, 1, { type: HalfFloatType, samples: 4 }), new RenderTarget(1, 1, { type: HalfFloatType, samples: 4 })];
  // @types/three leaves the transfer function's result untyped.
  const srgb = (target: RenderTarget) => sRGBTransferOETF(texture(target.texture, screenUV).xyz) as Node<"vec3">;
  const difference = new NodeMaterial();
  difference.fragmentNode = vec4(abs(srgb(targets[0]).sub(srgb(targets[1]))).mul(8), 1);
  const quad = new QuadMesh(difference);
  /** The original and the merged house without AO, each drawn to its target. */
  const drawBoth = () => {
    for (const [i, view] of (["original", "merged"] as const).entries()) {
      show(view);
      renderer.setRenderTarget(targets[i]);
      renderer.render(scene, viewOf(view));
    }
    renderer.setRenderTarget(null);
  };
  /**
   * How far the merged house's pixels are from the original's in the current view, without AO and with the rooms hidden,
   * which merged are lit by their baked lamps and reflect themselves rather than the environment: mean error and PSNR
   * over sRGB bytes.
   */
  const parity = async () => {
    const [rooms] = original.children.slice(1);
    rooms.visible = inside.visible = false;
    drawBoth();
    rooms.visible = inside.visible = true;
    const [a, b] = await Promise.all(targets.map((target) => renderer.readRenderTargetPixelsAsync(target, 0, 0, target.width, target.height)));
    // Half floats, read as their bits.
    const byte = (half: number) => {
      const v = Math.max(0, Math.min(1, DataUtils.fromHalfFloat(half)));
      return Math.round((v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055) * 255);
    };
    let sum = 0,
      squares = 0,
      count = 0;
    for (let i = 0; i < a.length; i += 4)
      for (let c = 0; c < 3; c++, count++) {
        const d = Math.abs(byte(Number(a[i + c])) - byte(Number(b[i + c])));
        sum += d;
        squares += d * d;
      }
    return { meanError: sum / count, psnr: 10 * Math.log10((255 * 255) / (squares / count)) };
  };
  /**
   * The GPU and the CPU time of a frame of `view`, medians over 9 runs of 20 frames drawn back to back into a target:
   * the GPU's from timestamp queries, NaN without them, and the CPU's the time `render` takes to record and submit a
   * frame. Each frame draws through a camera of its own, for which three renders the shadow map again, as it does once
   * per frame of the animation loop.
   */
  const frameTime = async (view: View) => {
    show(view);
    const draw = () => {
      renderer.setRenderTarget(targets[0]);
      renderer.render(scene, viewOf(view).clone());
      renderer.setRenderTarget(null);
    };
    draw();
    await renderer.resolveTimestampsAsync("render");
    const [gpu, cpu]: number[][] = [[], []];
    for (let run = 0; run < 9; run++) {
      const start = performance.now();
      for (let i = 0; i < 20; i++) draw();
      cpu.push((performance.now() - start) / 20);
      gpu.push(((await renderer.resolveTimestampsAsync("render")) ?? NaN) / 20);
    }
    const median = (times: number[]) => times.sort((a, b) => a - b)[times.length >> 1];
    return { gpu: median(gpu), cpu: median(cpu) };
  };

  let view: View = "ao";
  const resize = () => {
    const { width, height } = canvas.getBoundingClientRect();
    renderer.setSize(width, height, false);
    camera.aspect = width / Math.max(1, height);
    camera.updateProjectionMatrix();
    const size = renderer.getDrawingBufferSize(new Vector2());
    for (const target of targets) target.setSize(size.x, size.y);
  };
  new ResizeObserver(resize).observe(canvas);
  resize();

  /**
   * How long a first frame of `view` takes to draw, which compiles its pipelines, side by side, and uploads what its
   * load left for it.
   */
  const firstFrame = async (view: View) => {
    const start = performance.now();
    show(view);
    await renderer.compileAsync(scene, viewOf(view));
    renderer.setRenderTarget(targets[0]);
    renderer.render(scene, viewOf(view));
    renderer.setRenderTarget(null);
    await renderer.readRenderTargetPixelsAsync(targets[0], 0, 0, 1, 1);
    return performance.now() - start;
  };
  // Measured by day with the lamps on, which the original draws as lights.
  daylight(11);
  dim(1);
  const [originalFirst, mergedFirst] = [await firstFrame("original"), await firstFrame("ao")];

  const before = measure("original"),
    after = measure("ao");
  // three uploads each image as RGBA8 with every mip level, a third more.
  const images = new Set<ImageBitmap>();
  original.traverse((node) => {
    if (node instanceof Mesh)
      for (const value of Object.values(node.material)) if (value instanceof Texture && value.image instanceof ImageBitmap) images.add(value.image);
  });
  const originalTextureBytes = [...images].reduce((sum, { width, height }) => sum + (width * height * 4 * 4) / 3, 0);
  // Each geometry once: a merged mesh draws its depth first from the geometry it then draws.
  const geometryBytes = (object: Object3D) => {
    const geometries = new Set<BufferGeometry>();
    object.traverse((node) => {
      if (node instanceof Mesh) geometries.add(node.geometry);
    });
    let bytes = 0;
    for (const geometry of geometries)
      for (const attribute of [...Object.values(geometry.attributes), geometry.index]) bytes += attribute?.array.byteLength ?? 0;
    return bytes;
  };
  const [originalFrame, mergedFrame] = [await frameTime("original"), await frameTime("ao")];
  go("inside");
  const [originalInside, mergedInside] = [await frameTime("original"), await frameTime("ao")];
  go("outside");
  const measured = await parity();
  const rows = [
    ["", "Original", "Merged + AO"],
    ["Draw calls per frame", fmt(before.drawCalls), fmt(after.drawCalls)],
    ["Triangles per frame", fmt(before.triangles), fmt(after.triangles)],
    ["GPU time per frame, outside", `${originalFrame.gpu.toFixed(2)} ms`, `${mergedFrame.gpu.toFixed(2)} ms`],
    ["GPU time per frame, inside", `${originalInside.gpu.toFixed(2)} ms`, `${mergedInside.gpu.toFixed(2)} ms`],
    ["CPU time per frame, outside", `${originalFrame.cpu.toFixed(2)} ms`, `${mergedFrame.cpu.toFixed(2)} ms`],
    ["CPU time per frame, inside", `${originalInside.cpu.toFixed(2)} ms`, `${mergedInside.cpu.toFixed(2)} ms`],
    ["Texture memory", mb(originalTextureBytes), mb(textures.byteLength)],
    ["Geometry memory", mb(geometryBytes(original)), mb(geometryBytes(merged))],
    ["Loaded in", `${fmt(Math.round(originalMs))} ms`, `${fmt(Math.round(mergedMs))} ms`],
    ["First frame drawn in", `${fmt(Math.round(originalFirst))} ms`, `${fmt(Math.round(mergedFirst))} ms`],
  ];
  $("stats").innerHTML =
    rows
      .map(
        ([name, a, b], i) =>
          `<tr><td${i ? "" : ' class="head"'}>${name}</td><td class="num${i ? "" : " head"}">${a}</td><td class="num${i ? "" : " head"}">${b}</td></tr>`,
      )
      .join("") +
    `<tr><td>Difference without AO, rooms hidden, in this view</td><td class="num" colspan="2">${measured.meanError.toFixed(2)} / 255 mean, ${measured.psnr.toFixed(1)} dB PSNR</td></tr>`;
  const other = textures.tables ? "?tables=0" : "?tables=1";
  $("textures").innerHTML =
    `Sampled by handle through ${textures.tables ? "WebGPU resource tables" : "texture arrays, the polyfill"}. ` +
    `<a href="${other}">Use ${textures.tables ? "texture arrays" : "resource tables where available"}</a>.`;

  const choices = $("show");
  const views: View[] = ["ao", "merged", "original", "occlusion", "difference"];
  const pick = (next: View) => {
    view = next;
    for (const button of choices.querySelectorAll<HTMLButtonElement>("button")) button.setAttribute("aria-pressed", String(button.dataset.show === view));
  };
  choices.addEventListener("click", (event) => {
    const next = views.find((v) => event.target instanceof HTMLButtonElement && event.target.dataset.show === v);
    if (next) pick(next);
  });
  pick("ao");
  const cameras = $("camera");
  const pickPlace = (next: Place) => {
    go(next);
    for (const button of cameras.querySelectorAll<HTMLButtonElement>("button")) button.setAttribute("aria-pressed", String(button.dataset.camera === next));
  };
  cameras.addEventListener("click", (event) => {
    const next = event.target instanceof HTMLButtonElement ? event.target.dataset.camera : undefined;
    if (next === "outside" || next === "inside") pickPlace(next);
  });
  pickPlace("outside");
  const slider = (id: string, apply: (value: number) => string) => {
    const input = $(id);
    if (!(input instanceof HTMLInputElement)) throw new Error(`#${id} is not an input`);
    const update = () => ($(`${id}-value`).textContent = apply(Number(input.value)));
    input.addEventListener("input", update);
    update();
  };
  // The room's reflections captured again as the light outside changes, from the merged house.
  slider("hour", (hour) => {
    daylight(hour);
    show("ao");
    inside.reflections?.update(renderer, scene);
    return `${Math.floor(hour)}:${String(Math.round((hour % 1) * 60)).padStart(2, "0")}`;
  });
  slider("lamps", (share) => {
    dim(share);
    return share ? `${Math.round(share * 100)} %` : "off";
  });
  status.textContent = `${fmt(after.drawCalls)} draw calls instead of ${fmt(before.drawCalls)}`;
  renderer.setAnimationLoop(() => {
    controls.update();
    if (view === "difference") {
      drawBoth();
      quad.render(renderer);
    } else {
      show(view);
      renderer.render(scene, viewOf(view));
    }
  });
} catch (error) {
  status.className = "status err";
  status.textContent = `Could not load the house (${error instanceof Error ? error.message : String(error)}).`;
  throw error;
}
