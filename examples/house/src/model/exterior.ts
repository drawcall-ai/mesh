import * as THREE from "three/webgpu";
import { SkyPortal } from "@drawcall/mesh";
import { box, Parts } from "./geometry.ts";
import seedrandom from "seedrandom";
import * as M from "./materials.ts";
import { type Dressing, doorUnit, windowUnit } from "./openings.ts";
import { type Facade, facades } from "./facades.ts";
import { heights, type HouseParams, wallThickness as t } from "./params.ts";
import { roof } from "./roof.ts";
import { wallSlab } from "./wall.ts";

/**
 * The full-detail house: walls with openings, joinery, glass, roof, gutters, chimney.
 */
export function exterior(materials: M.Materials, p: HouseParams): THREE.Group {
  const r = seedrandom(String(p.seed));
  const parts = new Parts();
  for (const f of facades(p)) facade(materials, parts.at(f.frame), f, p, r);
  roof(materials, parts, p);
  // gravel drip strip along the base, where rain from the eaves lands
  const gravel = M.gravel(materials);
  const strip = 0.4;
  for (const z of [-1, 1]) parts.add(gravel, box(p.width + 2 * strip, 0.03, strip).translate(0, 0.015, z * (p.depth / 2 + strip / 2)));
  for (const x of [-1, 1]) parts.add(gravel, box(strip, 0.03, p.depth).translate(x * (p.width / 2 + strip / 2), 0.015, 0));
  const house = parts.build("house");
  // sunlight falls through the windows into the rooms
  for (const mesh of house.children) if (mesh instanceof THREE.Mesh && mesh.material === M.glass(materials)) mesh.castShadow = false;
  // the rooms' daylight comes in by the windows and the door, which the bake aims its AO's rays through
  for (const f of facades(p))
    for (const o of f.door ? [...f.windows, f.door] : f.windows) {
      const portal = new SkyPortal(o.w, o.h);
      portal.applyMatrix4(new THREE.Matrix4().makeTranslation(o.x, o.y + o.h / 2, 0).premultiply(f.frame));
      house.add(portal);
    }
  return house;
}

function facade(materials: M.Materials, parts: Parts, f: Facade, p: HouseParams, r: seedrandom.PRNG) {
  const { eave, ridge } = heights(p);
  const half = f.length / 2;
  const outline = f.gable
    ? [new THREE.Vector2(-half, 0), new THREE.Vector2(half, 0), new THREE.Vector2(half, eave), new THREE.Vector2(0, ridge), new THREE.Vector2(-half, eave)]
    : [new THREE.Vector2(-half, 0), new THREE.Vector2(half, 0), new THREE.Vector2(half, eave), new THREE.Vector2(-half, eave)];

  const { windows, door } = f;
  const wall = M.wall(materials, p);
  // A wall is its outer face alone, which casts from both sides: rooms behind it, closed by their own walls right at
  // their faces, would otherwise take the sun at their seams, where the shadow map's bias leaves a gap.
  wall.shadowSide = THREE.DoubleSide;
  parts.add(wall, wallSlab(outline, door ? [...windows, door] : windows, t));

  const dressing: Dressing = {
    frame: M.paint(materials, p.trim),
    sill: M.concrete(materials),
    surround: p.wall.kind === "stucco" ? wall : null,
    lintel: p.wall.kind === "brick" ? M.brick(materials) : null,
    shutters: p.shutters ? M.paint(materials, p.shutters) : null,
  };
  for (const o of windows) windowUnit(materials, parts, o, { ...dressing, shutters: o.y > eave ? null : dressing.shutters }, r);
  if (door) doorUnit(materials, parts, door, M.paint(materials, p.trim), M.paint(materials, p.door), M.concrete(materials), t);

  // plinth band, interrupted by the door and its steps
  // long facades stop at the gable walls' inner faces, so their bands reach over the corners
  const reach = half + (f.gable ? 0.025 : t + 0.025);
  const spans: [number, number][] = door
    ? [
        [-reach, door.x - door.w / 2 - 0.05],
        [door.x + door.w / 2 + 0.05, reach],
      ]
    : [[-reach, reach]];
  for (const [a, b] of spans) parts.add(M.plinth(materials), box(b - a, p.plinth, 0.05).translate((a + b) / 2, p.plinth / 2, 0));

  if (p.wall.kind === "stucco") {
    for (let floor = 1; floor < p.floors; floor++) {
      const y = p.plinth + floor * p.floorHeight - 0.12;
      parts.add(wall, box(2 * reach + 0.01, 0.16, 0.03).translate(0, y, 0.015));
    }
  }
}
