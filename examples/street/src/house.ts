import { publicURL } from "@drawcall/cache";
import { exterior } from "@drawcall/mesh-example-suburban-house/exterior.ts";
import { interior } from "@drawcall/mesh-example-suburban-house/interior.ts";
import { low } from "@drawcall/mesh-example-suburban-house/low.ts";
import { TableMaterials, type Materials } from "@drawcall/mesh-example-suburban-house/materials.ts";
import { houseParams } from "@drawcall/mesh-example-suburban-house/params.ts";
import { Group, LoadingManager, type Object3D } from "three/webgpu";

// The suburban house, variant 0, standing at the origin facing +z, in the parts the street draws it from.

const params = houseParams(0);
const manager = new LoadingManager();
// Public files load by their paths below public/: below the page's base or, in Node, from public/.
manager.setURLModifier(publicURL);

/** The parts `make` makes from the house's materials, their textures loaded. */
async function built(make: (materials: Materials) => Object3D[]): Promise<Group> {
  const materials = new TableMaterials(manager, "suburban-house/");
  const group = new Group().add(...make(materials));
  await materials.ready();
  return group;
}

/** The house's outside. */
export const outside = () => built((m) => [exterior(m, params)]);
/** The house's rooms, which its outside bakes behind its windows. */
export const rooms = () => built((m) => [interior(m, params)]);
/** The whole house: its outside, its rooms, and the outside's faces seen from them, such as its window frames'. */
export const whole = () => built((m) => [exterior(m, params), exterior(m, params, true), interior(m, params)]);
/** The house's low shell, which its outside bakes onto. */
export const shell = () => low(params);
