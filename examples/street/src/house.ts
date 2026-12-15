import { resolvePublicURL } from "@drawcall/cache";
import { ReflectionProbe } from "@drawcall/mesh";
import { exterior } from "@drawcall/mesh-example-suburban-house/exterior.ts";
import { box3, floorPlan } from "@drawcall/mesh-example-suburban-house/floorplan.ts";
import { interior } from "@drawcall/mesh-example-suburban-house/interior.ts";
import { ceilingLamp, probePosition } from "@drawcall/mesh-example-suburban-house/lighting.ts";
import { low } from "@drawcall/mesh-example-suburban-house/low.ts";
import { TableMaterials } from "@drawcall/mesh-example-suburban-house/materials.ts";
import { houseParams } from "@drawcall/mesh-example-suburban-house/params.ts";
import { Group, LoadingManager } from "three/webgpu";

// The suburban house, variant 0, standing at the origin facing +z.

const params = houseParams(0);

/**
 * The whole house, its textures loaded: its outside, its rooms, and in each room a ceiling lamp and a reflection probe,
 * which merging bakes into a light map and the room's reflections.
 */
export async function house(): Promise<Group> {
  const manager = new LoadingManager();
  // Public files load by their paths below public/: below the page's base or, in Node, from public/.
  manager.setURLModifier(resolvePublicURL);
  const materials = new TableMaterials(manager, "/suburban-house/");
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
