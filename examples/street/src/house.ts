import { publicURL } from "@drawcall/cache";
import { ReflectionProbe, partition } from "@drawcall/mesh";
import { exterior } from "@drawcall/mesh-example-suburban-house/exterior.ts";
import { box3, floorPlan } from "@drawcall/mesh-example-suburban-house/floorplan.ts";
import { interior } from "@drawcall/mesh-example-suburban-house/interior.ts";
import { ceilingLamp, probePosition } from "@drawcall/mesh-example-suburban-house/lighting.ts";
import { low } from "@drawcall/mesh-example-suburban-house/low.ts";
import { TableMaterials } from "@drawcall/mesh-example-suburban-house/materials.ts";
import { houseParams, wallThickness } from "@drawcall/mesh-example-suburban-house/params.ts";
import { LoadingManager, Vector3, type Box3, type Object3D, type Triangle } from "three/webgpu";

// The suburban house, variant 0, standing at the origin facing +z.

const params = houseParams(0);

/**
 * The house in the parts it merges into: its outside, which no lamp lights, then each room of the floor plan with its
 * ceiling lamp, its reflection probe and the window and door frames' faces seen from it, their textures loaded.
 */
export async function parts(): Promise<Object3D[]> {
  const manager = new LoadingManager();
  // Public files load by their paths below public/: below the page's base or, in Node, from public/.
  manager.setURLModifier(publicURL);
  const materials = new TableMaterials(manager, "suburban-house/");
  const outside = exterior(materials, params);
  outside.userData.bake = { light: false };
  const plan = floorPlan(params);
  const boxes = plan.rooms.map(({ box }) => box3(box));
  // The frames' faces seen from inside stand in the outer walls, beyond the rooms' boxes: each goes to the room whose box,
  // grown into the walls short of their outer face, holds its centre, and the rest, such as the shutters' and bands'
  // faces against the walls, which no room sees, to the outside.
  const within = (box: Box3) => {
    const reach = box.clone().expandByScalar(0.8 * wallThickness);
    return (triangle: Triangle) => reach.containsPoint(triangle.getMidpoint(new Vector3()));
  };
  const frames = partition(exterior(materials, params, true), [...boxes.map(within), () => true]);
  outside.attach(frames[boxes.length]);
  const rooms = [...interior(materials, params).children].map((room, i) => {
    const { box } = plan.rooms[i];
    const probe = new ReflectionProbe(boxes[i]);
    probe.position.copy(probePosition(box));
    return room.add(ceilingLamp(box), probe).attach(frames[i]);
  });
  await materials.ready();
  return [outside, ...rooms];
}

/** The house's low shell, which its outside bakes onto. */
export const shell = () => low(params);
