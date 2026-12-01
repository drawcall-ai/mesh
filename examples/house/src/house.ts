import { publicURL } from "@drawcall/cache";
import { Fn, clamp, max, mix, mx_noise_float, positionWorld, smoothstep, vec3 } from "three/tsl";
import {
  Box3,
  BoxGeometry,
  Group,
  LoadingManager,
  Mesh,
  MeshStandardMaterial,
  MeshStandardNodeMaterial,
  PlaneGeometry,
  PointLight,
  Vector3,
  type Material,
  type Node,
} from "three/webgpu";
import { ReflectionProbe } from "@drawcall/mesh";
import { house as variant } from "../public/suburban-house/model.ts";
import { interior } from "../public/suburban-house/interior.ts";
import { floorPlan } from "../public/suburban-house/floorplan.ts";
import { Materials, surface } from "../public/suburban-house/materials.ts";
import { SKY } from "../public/suburban-house/finishes.ts";
import { picketFence } from "./fence.ts";
import { garden } from "./garden.ts";

// The Drawcall Market's suburban house, built from its source: a mesh per material, with Poly Haven textures, in a
// garden of imported models. Its outside and its rooms load apart: faces seen from inside, the walls' inner faces and
// the room sides of window frames, sills and reveals, load with the rooms; faces seen from outside with the outside.

/** Where a part of the house loads from: its textures, and its imported models. */
function folders() {
  const manager = new LoadingManager();
  // Public files load beside the page, below its base; in Node, as the cache plugin runs the source, from public/.
  // Textures embedded in a model load from blob: URLs, which stay as they are.
  manager.setURLModifier((url) => (url.startsWith("blob:") ? url : publicURL(new URL(url).pathname)));
  const root = globalThis.location?.href ?? "http://localhost/";
  return { manager, house: new URL("suburban-house/", root), models: new URL("models/", root) };
}

/**
 * House variant 0's rooms with their textures loaded, the rooms' models, and a lamp in each room's ceiling light: a
 * warm point light inside its shade. To `merge`, also a reflection probe in each room, at eye height away from its
 * lamp, which hangs over the room's centre.
 */
export async function rooms({ merge }: { merge: boolean }): Promise<Group> {
  const { manager, house, models } = folders();
  const materials = merge ? new TableMaterials(manager, house) : new Materials(manager, house);
  const { params } = variant(0);
  // The outside's faces seen from inside, such as the room sides of its window frames and sills.
  const joinery = variant(0).exterior(materials, params, true);
  const group = new Group().add(interior(materials, params), joinery, await garden(manager, models, true));
  for (const { box } of floorPlan(params).rooms) {
    // A 60 W bulb's 60 candela.
    const lamp = new PointLight(LAMP, (60 * SKY) / 10_000, 0, 2);
    lamp.position.set((box.x0 + box.x1) / 2, box.y1 - 0.63, (box.z0 + box.z1) / 2);
    group.add(lamp);
    if (!merge) continue;
    const probe = new ReflectionProbe(new Box3(new Vector3(box.x0, box.y0, box.z0), new Vector3(box.x1, box.y1, box.z1)));
    probe.position.set(box.x0 + 0.25 * (box.x1 - box.x0), Math.min(box.y0 + 1.5, box.y1 - 0.3), box.z0 + 0.25 * (box.z1 - box.z0));
    group.add(probe);
  }
  await materials.ready();
  return group;
}

/**
 * House variant 0's outside with its textures loaded, on a lawn behind a picket fence, with the garden's models. Its
 * weathered surfaces shade grime with nodes; `merge` keeps their strength in `userData.weather` instead, which a
 * material table holds, for `weather` to shade again after merging.
 */
export async function outside({ merge }: { merge: boolean }): Promise<Group> {
  const { manager, house, models } = folders();
  const materials = merge ? new TableMaterials(manager, house) : new Materials(manager, house);
  const { params } = variant(0);
  const building = variant(0).exterior(materials, params);
  const lawn = new Mesh(new PlaneGeometry(36, 36).rotateX(-Math.PI / 2), new MeshStandardMaterial({ name: "lawn", color: LAWN, roughness: 1 }));
  lawn.receiveShadow = true;
  // White paint over the grain of wood.
  const fence = picketFence(surface(materials, "wood_table_001", { color: "#ebe8e0", albedo: false, normalScale: 0.4 }), 14);
  fence.position.set(-16.8, 0, 13);
  building.add(lawn, fence, porchLight(), await garden(manager, models, false));
  await materials.ready();
  return building;
}

/** A lantern on the front wall beside the door, glowing, and its lamp just in front of it. */
function porchLight(): Group {
  const lantern = new Mesh(
    new BoxGeometry(0.14, 0.24, 0.1),
    new MeshStandardMaterial({ name: "lantern", color: "#efe8d8", emissive: LAMP, emissiveIntensity: (850 * SKY) / 10_000 }),
  );
  lantern.position.set(0.85, 2.45, 4.65);
  const lamp = new PointLight(LAMP, (60 * SKY) / 10_000, 0, 2);
  lamp.position.set(0.85, 2.45, 4.78);
  return new Group().add(lantern, lamp);
}

/** The colour of the house's lamps, a warm white bulb's. */
export const LAMP = "#ffd29e";

/** The lawn's colour, a dry summer lawn's, which the sky's ground below the horizon takes too, the lawn running into it. */
export const LAWN = "#6f8050";

/** The house's materials with their weathering as `userData.weather`. */
class TableMaterials extends Materials {
  override material(key: string, make: () => Material): Material {
    return super.material(key, () => {
      const material = make();
      if (material instanceof MeshStandardNodeMaterial && material.colorNode) {
        // A surface's key is its texture set and its options as JSON, which hold the weathering strength.
        material.userData.weather = JSON.parse(key.slice(key.indexOf("|") + 1)).weather;
        material.colorNode = null;
      }
      return material;
    });
  }
}

/**
 * The house's weathering of `strength`, from its materials.ts, which does not export it: broad blotches, rain
 * streaks and splash dirt along the bottom, in world space, where the house stands at the origin on the ground.
 */
export const weather = Fn(([strength]: [Node<"float">]) => {
  const p = positionWorld;
  const noise = (q: Node<"vec3">) => mx_noise_float(q, 0.5, 0.5);
  const blotch = noise(p.mul(0.6))
    .mul(0.55)
    .add(noise(p.mul(2.1)).mul(0.3))
    .add(noise(p.mul(8)).mul(0.15));
  const streak = noise(vec3(p.x.mul(7).add(p.z.mul(7)), p.y.mul(0.4), 0)).mul(noise(p.mul(1.3)));
  const splash = smoothstep(0, 0.7, p.y).oneMinus();
  const dirt = blotch
    .sub(0.45)
    .mul(0.7)
    .add(max(streak.sub(0.3), 0).mul(1.6))
    .add(splash.mul(noise(p.mul(5)).mul(0.5).add(0.45)));
  return mix(vec3(1), vec3(0.5, 0.45, 0.37), clamp(dirt.mul(strength), -0.25, 0.9));
});
