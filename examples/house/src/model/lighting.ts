import * as THREE from "three/webgpu";
import { SKY } from "./finishes.ts";
import type { Box } from "./floorplan.ts";

/** The colour of the house's lamps, a warm white bulb's. */
export const LAMP = "#ffd29e";

/** A 60 W bulb: 60 candela. */
export const bulb = () => new THREE.PointLight(LAMP, (60 * SKY) / 10_000, 0, 2);

/** A ceiling light's shade, an open cone: its radius at the top and at its open bottom, its height, and how far its middle hangs below the ceiling. */
export const SHADE = { top: 0.06, bottom: 0.2, height: 0.18, drop: 0.58 };

/** How far a ceiling light's bulb hangs below its shade's middle, inside the shade. */
const BULB = 0.05;

/** The middle of a room's ceiling light, under the ceiling over the room's centre, `drop` below it. */
const underCeiling = (box: Box, drop: number) => new THREE.Vector3((box.x0 + box.x1) / 2, box.y1 - drop, (box.z0 + box.z1) / 2);

/** A room's ceiling lamp: a bulb inside the ceiling light's shade over the room's centre. */
export function ceilingLamp(box: Box): THREE.PointLight {
  const lamp = bulb();
  lamp.position.copy(underCeiling(box, SHADE.drop + BULB));
  return lamp;
}

/** The middle of the open bottom of a room's ceiling light's shade, where its bulb lights it from inside. */
export const shadeOpening = (box: Box) => underCeiling(box, SHADE.drop + SHADE.height / 2);

/** Where a room's reflection probe stands: at eye height, away from its ceiling lamp, whose light up close would show in every reflection. */
export function probePosition(box: Box): THREE.Vector3 {
  return new THREE.Vector3(box.x0 + 0.25 * (box.x1 - box.x0), Math.min(box.y0 + 1.5, box.y1 - 0.3), box.z0 + 0.25 * (box.z1 - box.z0));
}
