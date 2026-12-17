import { resolvePublicURL } from "@drawcall/cache";
import { Fn, clamp, max, mix, mx_noise_float, positionWorld, smoothstep, vec3 } from "three/tsl";
import { BoxGeometry, Group, LoadingManager, Mesh, MeshStandardMaterial, PlaneGeometry, Vector3, type Node } from "three/webgpu";
import { ReflectionProbe } from "@drawcall/mesh";
import { exterior } from "./model/exterior.ts";
import { interior } from "./model/interior.ts";
import { box3, floorPlan } from "./model/floorplan.ts";
import { Materials, TableMaterials, surface } from "./model/materials.ts";
import { houseParams } from "./model/params.ts";
import { SKY } from "./model/finishes.ts";
import { LAMP, bulb, ceilingLamp, probePosition } from "./model/lighting.ts";
import { picketFence } from "./fence.ts";
import { garden } from "./garden.ts";

// The Drawcall Market's suburban house, built from its source: a mesh per material, with Poly Haven textures, in a
// garden of imported models.

/**
 * House variant 0 with its textures loaded: its outside on a lawn behind a picket fence, its rooms with their models
 * and a ceiling lamp each, the garden's models, and to `merge`, a reflection probe in each room. Its weathered surfaces
 * shade grime with nodes; `merge` keeps their strength in `userData.weather` instead, which a material table holds, for
 * `weather` to shade again after merging.
 */
export async function house({ merge }: { merge: boolean }): Promise<Group> {
  const manager = new LoadingManager();
  // Public files load by their paths below public/.
  manager.setURLModifier(resolvePublicURL);
  const materials = merge ? new TableMaterials(manager) : new Materials(manager);
  const params = houseParams(0);
  const lawn = new Mesh(new PlaneGeometry(36, 36).rotateX(-Math.PI / 2), new MeshStandardMaterial({ name: "lawn", color: LAWN, roughness: 1 }));
  lawn.receiveShadow = true;
  // White paint over the grain of wood.
  const fence = picketFence(surface(materials, "wood_table_001", { color: "#ebe8e0", albedo: false, normalScale: 0.4 }), 14);
  fence.position.set(-16.8, 0, 13);
  const group = new Group().add(exterior(materials, params), interior(materials, params), lawn, fence, porchLight(), await garden(manager));
  for (const { box } of floorPlan(params).rooms) {
    group.add(ceilingLamp(box));
    if (!merge) continue;
    const probe = new ReflectionProbe(box3(box));
    probe.position.copy(probePosition(box));
    group.add(probe);
  }
  await materials.ready();
  return group;
}

/** Where the porch light's lamp is: on the front wall beside the door, just in front of its lantern. */
export const PORCH = new Vector3(0.85, 2.45, 4.78);

/** The porch light's lantern, a glowing box on the front wall: its middle and its size. */
export const LANTERN = { center: new Vector3(PORCH.x, PORCH.y, PORCH.z - 0.13), size: new Vector3(0.14, 0.24, 0.1) };

/** A lantern on the front wall beside the door, glowing, and its lamp just in front of it. */
function porchLight(): Group {
  const lantern = new Mesh(
    new BoxGeometry(LANTERN.size.x, LANTERN.size.y, LANTERN.size.z),
    new MeshStandardMaterial({ name: "lantern", color: "#efe8d8", emissive: LAMP, emissiveIntensity: (850 * SKY) / 10_000 }),
  );
  lantern.position.copy(LANTERN.center);
  const lamp = bulb();
  lamp.position.copy(PORCH);
  return new Group().add(lantern, lamp);
}

/** The lawn's colour, a dry summer lawn's, which the sky's ground below the horizon takes too, the lawn running into it. */
export const LAWN = "#6f8050";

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
