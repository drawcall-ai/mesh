import { CachedLodLoader, Lod } from "@drawcall/lod";
import { CachedMeshLoader, bindlessDevice } from "@drawcall/mesh";
import { Headset } from "@drawcall/mesh-example-headset";
import { vec3 } from "three/tsl";
import {
  Color,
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

// 128 copies of one house along four streets, drawn by one Lod: up close the house merged by @drawcall/mesh, further
// away the levels @drawcall/lod bakes from it, each level drawn once for every house that shows it.

const renderer = new WebGPURenderer({ antialias: true, device: await bindlessDevice({ xrCompatible: true }) });
renderer.xr.enabled = true;
renderer.toneMapping = NeutralToneMapping;
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
document.body.append(renderer.domElement);
await renderer.init();

const scene = new Scene();
// One sky, as the background and, as a texture, which lod's rooms need, the light the houses reflect.
scene.background = new Color("#b9cde0");
scene.environment = new PMREMGenerator(renderer).fromScene(Object.assign(new Scene(), { background: scene.background })).texture;
scene.add(new Mesh(new PlaneGeometry(3000, 3000).rotateX(-Math.PI / 2), new MeshStandardMaterial({ color: "#6f8050" })));

// The cache below the page's base, such as /mesh/street/ on GitHub Pages, from which lod finds the app's base that its
// levels' keys hold.
const basePath = `${import.meta.env.BASE_URL}_cache/`;
const [house, levels] = await Promise.all([
  new CachedMeshLoader().loadAsync({ source: async () => (await import("./house.ts")).whole(), bake: { ao: true } }),
  new CachedLodLoader(undefined, { basePath }).loadAsync({
    source: async () => (await import("./house.ts")).outside(),
    levels: [
      { type: "baked", low: async () => (await import("./house.ts")).shell(), interior: async () => (await import("./house.ts")).rooms(), maxPixels: 200 },
      { type: "baked", low: async () => (await import("./house.ts")).shell(), textureSize: 128, maxPixels: 40 },
      { type: "empty", maxPixels: 3 },
    ],
  }),
]);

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
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(180, 1.7, 0);
controls.maxPolarAngle = Math.PI / 2;
const resize = () => {
  renderer.setSize(innerWidth, innerHeight);
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
};
addEventListener("resize", resize);
resize();

const headset = await Headset.find(renderer, vec3(1), reportError);
if (headset) {
  const button = document.body.appendChild(document.createElement("button"));
  button.textContent = "Enter VR";
  button.style.cssText = "position: fixed; bottom: 16px; left: 16px; font: 16px system-ui";
  button.addEventListener("click", () => headset.enter(camera).catch(reportError));
}

renderer.setAnimationLoop(() => {
  if (street.error) {
    renderer.setAnimationLoop(null);
    throw street.error;
  }
  if (headset?.presenting) return headset.render(scene);
  controls.update();
  renderer.render(scene, camera);
});
