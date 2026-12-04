import { publicURL } from "@drawcall/cache";
import { ReflectionProbe } from "@drawcall/mesh";
import { exterior } from "@drawcall/mesh-example-suburban-house/exterior.ts";
import { PARTITION, box3, floorPlan } from "@drawcall/mesh-example-suburban-house/floorplan.ts";
import { interior } from "@drawcall/mesh-example-suburban-house/interior.ts";
import { ceilingLamp, probePosition } from "@drawcall/mesh-example-suburban-house/lighting.ts";
import { low } from "@drawcall/mesh-example-suburban-house/low.ts";
import { TableMaterials, type Materials } from "@drawcall/mesh-example-suburban-house/materials.ts";
import { houseParams } from "@drawcall/mesh-example-suburban-house/params.ts";
import { Group, LoadingManager, type Object3D } from "three/webgpu";
import { split } from "./split.ts";

// The suburban house, variant 0, standing at the origin facing +z, in the parts the street draws it from.

const params = houseParams(0);
const manager = new LoadingManager();
// Public files load by their paths below public/: below the page's base or, in Node, from public/.
manager.setURLModifier(publicURL);

/** What `make` makes from the house's materials, their textures loaded. */
async function built(make: (materials: Materials) => Group): Promise<Group> {
  const materials = new TableMaterials(manager, "suburban-house/");
  const object = make(materials);
  await materials.ready();
  return object;
}

/** In each room a ceiling lamp and a reflection probe, which merging bakes into a light map and the room's reflections. */
const lighting = () =>
  floorPlan(params).rooms.flatMap(({ box }) => {
    const probe = new ReflectionProbe(box3(box));
    probe.position.copy(probePosition(box));
    return [ceilingLamp(box), probe];
  });

/** The house's outside. */
export const outside = () => built((m) => exterior(m, params));
/** The house's inside: its rooms with their lamps and probes, and the outside's faces seen from them, such as its window frames'. */
export const inside = () => built((m) => new Group().add(interior(m, params), exterior(m, params, true), ...lighting()));
/** The house's low shell, which its outside bakes onto. */
export const shell = () => low(params);

/**
 * The merged inside as the floor plan's rooms, one child each, named by its kind: a merge draws by material rather than by
 * room. Each room's box grows to take its walls' faces but not the next room's, beyond the partition between them.
 */
export const rooms = (merged: Object3D) =>
  split(
    merged,
    floorPlan(params).rooms.map(({ kind, box }) => ({ name: kind, box: box3(box).expandByScalar(PARTITION / 2) })),
  );
