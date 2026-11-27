import { publicURL } from "@drawcall/cache";
import { Fn, clamp, max, mix, mx_noise_float, positionWorld, smoothstep, vec3 } from "three/tsl";
import { LoadingManager, Mesh, MeshStandardMaterial, MeshStandardNodeMaterial, PlaneGeometry, type Group, type Material, type Node } from "three/webgpu";
import { detailed, house as variant } from "../public/suburban-house/model.ts";
import { Materials, surface } from "../public/suburban-house/materials.ts";
import { picketFence } from "./fence.ts";
import { garden } from "./garden.ts";

// The Drawcall Market's suburban house, built from its source: a mesh per material, with Poly Haven textures, in a
// garden of imported models.

/**
 * House variant 0 with its textures loaded, on a lawn behind a picket fence, with the garden's and rooms' models. Its
 * weathered surfaces shade grime with nodes; `merge` keeps their strength in `userData.weather` instead, which a
 * material table holds, for `weather` to shade again after merging.
 */
export async function house({ merge }: { merge: boolean }): Promise<Group> {
  const manager = new LoadingManager();
  // In Node, as the cache plugin runs the source, public files load from public/. Textures embedded in a model load
  // from blob: URLs, which stay as they are.
  manager.setURLModifier((url) => (url.startsWith("blob:") ? url : publicURL(new URL(url).pathname)));
  const root = globalThis.location?.href ?? "http://localhost/";
  const folder = new URL("/suburban-house/", root);
  const materials = merge ? new TableMaterials(manager, folder) : new Materials(manager, folder);
  const building = detailed(materials, variant(0));
  const lawn = new Mesh(new PlaneGeometry(36, 36).rotateX(-Math.PI / 2), new MeshStandardMaterial({ name: "lawn", color: "#6f7d4f", roughness: 1 }));
  lawn.receiveShadow = true;
  // White paint over the grain of wood.
  const fence = picketFence(surface(materials, "wood_table_001", { color: "#ebe8e0", albedo: false, normalScale: 0.4 }), 14);
  fence.position.set(-16.8, 0, 13);
  building.add(lawn, fence, await garden(manager, new URL("/models/", root)));
  await materials.ready();
  return building;
}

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
