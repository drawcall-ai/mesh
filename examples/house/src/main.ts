import { bindless, bindlessDevice } from "@drawcall/bindless";
import { CachedMergedMeshLoader, MergedMaterial, materialId } from "@drawcall/mesh";
import { abs, sRGBTransferOETF, screenUV, texture, uniformArray, vec4 } from "three/tsl";
import {
  ACESFilmicToneMapping,
  Color,
  DataUtils,
  DirectionalLight,
  HalfFloatType,
  HemisphereLight,
  Mesh,
  NodeMaterial,
  PCFShadowMap,
  PMREMGenerator,
  PerspectiveCamera,
  QuadMesh,
  RenderTarget,
  Scene,
  Texture,
  Vector2,
  WebGPURenderer,
  type Node,
  type Object3D,
} from "three/webgpu";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { house, weather } from "./house.ts";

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
scene.background = new Color("#c9d6e3");
const camera = new PerspectiveCamera(30, 1, 0.5, 380);
camera.position.set(20.62, 18.17, 29.56);
const controls = new OrbitControls(camera, canvas);
controls.target.set(0.08, 5.14, 0.23);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.49;
controls.update();
const sun = new DirectionalLight("white", 3);
sun.position.set(12, 18, 9);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -14, right: 14, top: 14, bottom: -14, near: 1, far: 60 });
scene.add(sun, new HemisphereLight("#dbe6f5", "#5b5140", 1.5));

const fmt = (n: number) => n.toLocaleString("en-US");
const mb = (bytes: number) => `${(bytes / 2 ** 20).toFixed(1)} MB`;

try {
  const renderer = new WebGPURenderer({ canvas, antialias: true, device: await bindlessDevice() });
  await renderer.init();
  // Before a merged material first compiles, which would make them with the default options.
  const textures = bindless(renderer, { tables });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.toneMapping = ACESFilmicToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = PCFShadowMap;
  // Image-based light, as a scene's environment, which merged materials take as their sources did.
  scene.environment = new PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.5;

  let started = performance.now();
  const merged = await new CachedMergedMeshLoader().loadAsync({
    source: async () => {
      const { house } = await import("./house.ts");
      return house({ merge: true });
    },
  });
  const mergedMs = performance.now() - started;
  started = performance.now();
  const original = await house({ merge: false });
  const originalMs = performance.now() - started;

  // The weathering the house shades with nodes, shaded again per material from the strength the table kept.
  const strengths = merged.materials.map((material) => Number(material.userData.weather ?? 0));
  const grime = vec4(weather(uniformArray<"float">(strengths, "float").element(materialId)), 1);
  merged.traverse((node) => {
    if (node instanceof Mesh && node.material instanceof MergedMaterial) node.material.colorNode = node.material.colorNode.mul(grime);
  });
  scene.add(original, merged);

  const show = (object: Object3D) => {
    original.visible = object === original;
    merged.visible = object === merged;
  };
  // three renders a shadow map once per frame and camera: drawn in the same frame, the merged house is drawn through a
  // copy of the camera, so that it casts shadows of its own.
  const twin = camera.clone();
  const viewOf = (object: Object3D) => (object === merged ? twin.copy(camera) : camera);
  /** Draw calls and triangles of a frame with only `object` shown, its shadow pass included. */
  const measure = (object: Object3D) => {
    show(object);
    renderer.info.reset();
    renderer.render(scene, viewOf(object));
    return { ...renderer.info.render };
  };

  // Both drawn to linear targets and compared as sRGB bytes, without tone mapping.
  const targets = [new RenderTarget(1, 1, { type: HalfFloatType, samples: 4 }), new RenderTarget(1, 1, { type: HalfFloatType, samples: 4 })];
  // @types/three leaves the transfer function's result untyped.
  const srgb = (target: RenderTarget) => sRGBTransferOETF(texture(target.texture, screenUV).xyz) as Node<"vec3">;
  const difference = new NodeMaterial();
  difference.fragmentNode = vec4(abs(srgb(targets[0]).sub(srgb(targets[1]))).mul(8), 1);
  const quad = new QuadMesh(difference);
  const drawBoth = () => {
    for (const [i, object] of [original, merged].entries()) {
      show(object);
      renderer.setRenderTarget(targets[i]);
      renderer.render(scene, viewOf(object));
    }
    renderer.setRenderTarget(null);
  };
  /** How far the merged house's pixels are from the original's in the current view: mean error and PSNR over sRGB bytes. */
  const parity = async () => {
    drawBoth();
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

  let mode: "merged" | "original" | "difference" = "merged";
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

  const before = measure(original),
    after = measure(merged);
  // three uploads each image as RGBA8 with every mip level, a third more.
  const images = new Set<ImageBitmap>();
  original.traverse((node) => {
    if (node instanceof Mesh)
      for (const value of Object.values(node.material)) if (value instanceof Texture && value.image instanceof ImageBitmap) images.add(value.image);
  });
  const originalTextureBytes = [...images].reduce((sum, { width, height }) => sum + (width * height * 4 * 4) / 3, 0);
  const geometryBytes = (object: Object3D) => {
    let bytes = 0;
    object.traverse((node) => {
      if (!(node instanceof Mesh)) return;
      for (const attribute of [...Object.values(node.geometry.attributes), node.geometry.index]) bytes += attribute?.array.byteLength ?? 0;
    });
    return bytes;
  };
  const measured = await parity();
  const rows = [
    ["", "Original", "Merged"],
    ["Draw calls per frame", fmt(before.drawCalls), fmt(after.drawCalls)],
    ["Triangles per frame", fmt(before.triangles), fmt(after.triangles)],
    ["Texture memory", mb(originalTextureBytes), mb(textures.byteLength)],
    ["Geometry memory", mb(geometryBytes(original)), mb(geometryBytes(merged))],
    ["Loaded in", `${fmt(Math.round(originalMs))} ms`, `${fmt(Math.round(mergedMs))} ms`],
  ];
  $("stats").innerHTML =
    rows
      .map(
        ([name, a, b], i) =>
          `<tr><td${i ? "" : ' class="head"'}>${name}</td><td class="num${i ? "" : " head"}">${a}</td><td class="num${i ? "" : " head"}">${b}</td></tr>`,
      )
      .join("") +
    `<tr><td>Difference in this view</td><td class="num" colspan="2">${measured.meanError.toFixed(2)} / 255 mean, ${measured.psnr.toFixed(1)} dB PSNR</td></tr>`;
  const other = textures.tables ? "?tables=0" : "?tables=1";
  $("textures").innerHTML =
    `Sampled by handle through ${textures.tables ? "WebGPU resource tables" : "texture arrays, the polyfill"}. ` +
    `<a href="${other}">Use ${textures.tables ? "texture arrays" : "resource tables where available"}</a>.`;

  const choices = $("show");
  const pick = (next: typeof mode) => {
    mode = next;
    for (const button of choices.querySelectorAll<HTMLButtonElement>("button")) button.setAttribute("aria-pressed", String(button.dataset.show === mode));
  };
  choices.addEventListener("click", (event) => {
    const next = event.target instanceof HTMLButtonElement ? event.target.dataset.show : undefined;
    if (next === "merged" || next === "original" || next === "difference") pick(next);
  });
  pick("merged");
  status.textContent = `${fmt(after.drawCalls)} draw calls instead of ${fmt(before.drawCalls)}`;
  renderer.setAnimationLoop(() => {
    controls.update();
    if (mode === "difference") {
      drawBoth();
      quad.render(renderer);
    } else {
      show(mode === "merged" ? merged : original);
      renderer.render(scene, camera);
    }
  });
} catch (error) {
  status.className = "status err";
  status.textContent = `Could not load the house (${error instanceof Error ? error.message : String(error)}).`;
  throw error;
}
