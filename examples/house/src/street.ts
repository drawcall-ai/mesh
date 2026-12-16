import { resolvePublicURL } from "@drawcall/cache";
import { ReflectionProbe } from "@drawcall/mesh";
import { Group, LoadingManager, Matrix4 } from "three/webgpu";
import { exterior } from "./model/exterior.ts";
import { box3, floorPlan } from "./model/floorplan.ts";
import { interior } from "./model/interior.ts";
import { ceilingLamp, probePosition } from "./model/lighting.ts";
import { low } from "./model/low.ts";
import { TableMaterials } from "./model/materials.ts";
import { houseParams } from "./model/params.ts";

// The neighbours: the house without its garden, on the lots along the garden's street and three behind it.

const params = houseParams(0);

/**
 * The whole house, its textures loaded: its outside, its rooms, and in each room a ceiling lamp and a reflection probe,
 * which merging bakes into a light map and the room's reflections.
 */
export async function house(): Promise<Group> {
  const manager = new LoadingManager();
  // Public files load by their paths below public/: below the page's base or, in Node, from public/.
  manager.setURLModifier(resolvePublicURL);
  const materials = new TableMaterials(manager);
  const lighting = floorPlan(params).rooms.flatMap(({ box }) => {
    const probe = new ReflectionProbe(box3(box));
    probe.position.copy(probePosition(box));
    return [ceilingLamp(box), probe];
  });
  const group = new Group().add(exterior(materials, params), interior(materials, params), ...lighting);
  await materials.ready();
  return group;
}

/** The house's low shell, which its baked levels are baked onto. */
export const shell = () => low(params);

/** Lots along each side of a street, and their width; the streets run along x, 84 m apart. */
const [LOTS, WIDTH] = [16, 36];

/**
 * The lots of four streets, the first at z = 24 in front of the garden at the origin, the others behind it: 16 either side
 * of each street, each house facing its street, all but the garden's own.
 */
export function lots(): Matrix4[] {
  const lots: Matrix4[] = [];
  for (let row = 0; row < 4; row++)
    for (const south of [false, true])
      for (let lot = 0; lot < LOTS; lot++) {
        const [x, z] = [(lot - LOTS / 2) * WIDTH, row * -84 + (south ? 48 : 0)];
        if (x === 0 && z === 0) continue;
        lots.push(new Matrix4().makeRotationY(south ? Math.PI : 0).setPosition(x, 0, z));
      }
  return lots;
}
