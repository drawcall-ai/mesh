import * as THREE from "three/webgpu";
import { SKY } from "./finishes.ts";
import type { Box } from "./floorplan.ts";

/** The colour of the house's lamps, a warm white bulb's. */
export const LAMP = "#ffd29e";

/** A 60 W bulb: 60 candela. */
export const bulb = () => new THREE.PointLight(LAMP, (60 * SKY) / 10_000, 0, 2);

/** A room's ceiling lamp: a bulb inside the ceiling light's shade over the room's centre. */
export function ceilingLamp(box: Box): THREE.PointLight {
  const lamp = bulb();
  lamp.position.set((box.x0 + box.x1) / 2, box.y1 - 0.63, (box.z0 + box.z1) / 2);
  return lamp;
}

/** Where a room's reflection probe stands: at eye height, away from its ceiling lamp, whose light up close would show in every reflection. */
export function probePosition(box: Box): THREE.Vector3 {
  return new THREE.Vector3(box.x0 + 0.25 * (box.x1 - box.x0), Math.min(box.y0 + 1.5, box.y1 - 0.3), box.z0 + 0.25 * (box.z1 - box.z0));
}
