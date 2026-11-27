import { publicURL } from "@drawcall/cache";
import { Fn, clamp, max, mix, mx_noise_float, positionGeometry, smoothstep, vec3 } from "three/tsl";
import { LoadingManager, Mesh, MeshStandardMaterial, MeshStandardNodeMaterial, PlaneGeometry, type Group, type Material, type Node } from "three/webgpu";
import { detailed, house as variant } from "../public/suburban-house/model.ts";
import { Materials } from "../public/suburban-house/materials.ts";

// The Drawcall Market's suburban house, built from its source: a mesh per material, with Poly Haven textures.

/**
 * House variant 0 with its textures loaded, on a lawn. Its weathered surfaces shade grime with nodes; `merge` keeps
 * their strength in `userData.weather` instead, which a material table holds, for `weather` to shade again after
 * merging.
 */
export async function house({ merge }: { merge: boolean }): Promise<Group> {
  const manager = new LoadingManager();
  // In Node, as the cache plugin runs the source, public files load from public/.
  manager.setURLModifier((url) => publicURL(new URL(url).pathname));
  const folder = new URL("/suburban-house/", globalThis.location?.href ?? "http://localhost/");
  const materials = merge ? new TableMaterials(manager, folder) : new Materials(manager, folder);
  const building = detailed(materials, variant(0));
  // 36 m of lawn: an 18 m square around the house, which its AO reaches, and four strips around that, which no AO
  // reaches, so that they take almost no AO texels.
  const grass = new MeshStandardMaterial({ name: "lawn", color: "#6f7d4f", roughness: 1 });
  const lawn = (width: number, depth: number, x: number, z: number) => {
    const mesh = new Mesh(new PlaneGeometry(width, depth).rotateX(-Math.PI / 2).translate(x, 0, z), grass);
    mesh.receiveShadow = true;
    return mesh;
  };
  building.add(lawn(18, 18, 0, 0), lawn(36, 9, 0, -13.5), lawn(36, 9, 0, 13.5), lawn(9, 18, -13.5, 0), lawn(9, 18, 13.5, 0));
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
 * streaks and splash dirt along the bottom, in object space with the origin on the ground.
 */
export const weather = Fn(([strength]: [Node<"float">]) => {
  const p = positionGeometry;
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
