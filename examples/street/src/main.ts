import { CachedLodLoader, Lod } from "@drawcall/lod";
import { CachedMeshLoader, bindlessDevice } from "@drawcall/mesh";
import { Headset } from "@drawcall/mesh-example-headset";
import { SKY } from "@drawcall/mesh-example-suburban-house/finishes.ts";
import { color, vec3 } from "three/tsl";
import {
  Color,
  DirectionalLight,
  Group,
  Matrix4,
  Mesh,
  MeshStandardMaterial,
  NeutralToneMapping,
  PMREMGenerator,
  PerspectiveCamera,
  PlaneGeometry,
  Scene,
  WebGPURenderer,
} from "three/webgpu";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { CSMShadowNode } from "three/addons/csm/CSMShadowNode.js";

// 128 copies of one house along four streets, drawn by one Lod: up close the house merged by @drawcall/mesh, further
// away the levels @drawcall/lod bakes from it, each level in one draw for all the houses that show it.

const canvas = document.getElementById("stage");
if (!(canvas instanceof HTMLCanvasElement)) throw new Error("#stage is not a canvas");
const renderer = new WebGPURenderer({ canvas, antialias: true, device: await bindlessDevice({ xrCompatible: true }) });
renderer.xr.enabled = true;
renderer.toneMapping = NeutralToneMapping;
renderer.toneMappingExposure = 160;
renderer.shadowMap.enabled = true;
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
await renderer.init();

const scene = new Scene();
// Late dusk, its light on the scale of the house's lamps, so that the rooms they light show through the windows: one sky,
// as the background and, as a texture, which lod's rooms need, the light the houses reflect; and a low sun, which casts
// the houses' long shadows.
const sky = new Color("#9fb3cf").multiplyScalar((0.003 * SKY) / Math.PI);
// A node rather than a clear colour, which a headset's view would show unexposed.
scene.backgroundNode = color(sky);
scene.environment = new PMREMGenerator(renderer).fromScene(Object.assign(new Scene(), { background: sky })).texture;
// The sun, its light coming from `position` towards the target, casts shadows in three cascades of maps out to 300 m from
// the viewer, sharpest nearest.
const sun = new DirectionalLight("#ffb070", 0.01 * SKY);
sun.position.set(-0.6, 0.15, 0.65);
sun.castShadow = true;
sun.shadow.mapSize.set(1024, 1024);
const maxFar = 300;
const lightMargin = 100;
// Deep enough along the light for any cascade's slice of the page's view up to four times wider than tall, or of a
// headset's, set back by the margin.
Object.assign(sun.shadow.camera, { near: 1, far: lightMargin + 4 * maxFar });
sun.shadow.normalBias = 0.05;
const cascades = new CSMShadowNode(sun, { cascades: 3, maxFar, lightMargin });
sun.shadow.shadowNode = cascades;
const ground = new Mesh(new PlaneGeometry(3000, 3000).rotateX(-Math.PI / 2), new MeshStandardMaterial({ color: "#6f8050" }));
ground.receiveShadow = true;
scene.add(sun, sun.target, ground);
/** Fit the cascades to `viewer`, once they have been set up with the scene's first draw. */
const follow = (viewer: PerspectiveCamera) => {
  if (!cascades.camera) return;
  cascades.camera = viewer;
  cascades.updateFrustums();
};

const [outside, inside, levels] = await Promise.all([
  new CachedMeshLoader().loadAsync({ source: async () => (await import("./house.ts")).outside(), bake: { ao: true } }),
  new CachedMeshLoader().loadAsync({ source: async () => (await import("./house.ts")).inside(), bake: { ao: true } }),
  new CachedLodLoader().loadAsync({
    source: async () => (await import("./house.ts")).outside(),
    levels: [
      {
        type: "baked",
        low: async () => (await import("./house.ts")).shell(),
        // Seen through the windows: the inside as merged, its lamps baked into its light map, a child per room. Its load
        // repeats the page's inside load as written, so that both read one cached entry.
        interior: async () =>
          (await import("./house.ts")).rooms(
            await new CachedMeshLoader().loadAsync({ source: async () => (await import("./house.ts")).inside(), bake: { ao: true } }),
          ),
        // The merged house only for the nearest houses, taller than 320 pixels: drawn for more, it costs a headset's frame
        // more than it has.
        maxPixels: 320,
      },
      {
        type: "baked",
        low: async () => (await import("./house.ts")).shell(),
        interior: async () =>
          (await import("./house.ts")).rooms(
            await new CachedMeshLoader().loadAsync({ source: async () => (await import("./house.ts")).inside(), bake: { ao: true } }),
          ),
        textureSize: 128,
        maxPixels: 40,
      },
      { type: "empty", maxPixels: 3 },
    ],
  }),
]);
// The inside drawn after the outside, so that where the outside's walls hide it, its fragments fail the depth test
// before they are shaded.
inside.traverse((node) => (node.renderOrder = 1));
const house = new Group().add(outside, inside);

// The merged house in place of the ladder's source, on 16 lots either side of each street, facing it.
const street = new Lod([{ object: house }, ...levels.slice(1)], 128);
for (let i = 0; i < street.count; i++) {
  const south = Math.floor(i / 16) % 2 === 0;
  const z = -Math.floor(i / 32) * 84 + (south ? 24 : -24);
  street.setMatrixAt(i, new Matrix4().makeRotationY(south ? Math.PI : 0).setPosition(((i % 16) - 7.5) * 36, 0, z));
}
scene.add(street);

const camera = new PerspectiveCamera(50, 1, 0.1, 3000);
camera.position.set(280, 1.7, 2.5);
const controls = new OrbitControls(camera, canvas);
controls.target.set(180, 1.7, 0);
controls.maxPolarAngle = Math.PI / 2;
const resize = () => {
  renderer.setSize(canvas.clientWidth, canvas.clientHeight, false);
  camera.aspect = canvas.clientWidth / Math.max(1, canvas.clientHeight);
  camera.updateProjectionMatrix();
};
new ResizeObserver(resize).observe(canvas);
resize();

const headset = await Headset.find(renderer, vec3(1), reportError);
const vr = document.getElementById("vr");
if (!vr) throw new Error("#vr is missing");
if (headset) {
  vr.hidden = false;
  vr.addEventListener("click", () => headset.enter(camera).catch(reportError));
}

renderer.setAnimationLoop(() => {
  if (street.error) {
    renderer.setAnimationLoop(null);
    throw street.error;
  }
  if (headset?.presenting) {
    follow(headset.camera);
    return headset.render(scene);
  }
  controls.update();
  follow(camera);
  renderer.render(scene, camera);
});
