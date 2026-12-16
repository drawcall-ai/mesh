import { Halos } from "@drawcall/glow";
import { Color, Mesh, MeshStandardMaterial, Vector3, type Object3D } from "three/webgpu";
import { STAR } from "./space.ts";

/** How far a halo's light reaches past its source, and its light for a radiance of 1. */
const [RADIUS, LIGHT] = [0.35, 0.04];
/** How far away the star's halo stands, around its disc, which spans 0.0316 radians. */
const STAR_DISTANCE = 6000;

/**
 * The halos of `ship`'s glowing surfaces and of the star, in place of bloom: each surface as its bounding box reads, a
 * point for a small one, a line for a strip, and a rectangle for a screen, a window or a nozzle.
 */
export function halos(ship: Object3D): Halos {
  ship.updateMatrixWorld(true);
  const sources: ((halos: Halos, index: number) => void)[] = [];
  ship.traverse((mesh) => {
    if (!(mesh instanceof Mesh && mesh.material instanceof MeshStandardMaterial && mesh.material.emissiveIntensity > 0)) return;
    const { emissive, emissiveIntensity } = mesh.material;
    const color = emissive.clone().multiplyScalar(emissiveIntensity * LIGHT);
    mesh.geometry.computeBoundingBox();
    const box = mesh.geometry.boundingBox!;
    const center = box.getCenter(new Vector3()).applyMatrix4(mesh.matrixWorld);
    // The box's half sides in the world, longest first.
    const size = box.getSize(new Vector3()).multiplyScalar(0.5);
    const [a, b] = [0, 1, 2]
      .map((axis) => new Vector3().setFromMatrixColumn(mesh.matrixWorld, axis).multiplyScalar(size.getComponent(axis)))
      .sort((p, q) => q.length() - p.length());
    sources.push((halos, i) => {
      if (a.length() < 0.25) halos.setPointAt(i, center, RADIUS, a.length());
      else if (a.length() > 3 * b.length()) halos.setLineAt(i, center.clone().sub(a), center.clone().add(a), RADIUS, b.length());
      else halos.setRectAt(i, center, a.clone().multiplyScalar(2), b.clone().multiplyScalar(2), RADIUS);
      halos.setColorAt(i, color);
    });
  });
  const halos = new Halos(sources.length + 1);
  sources.forEach((place, i) => place(halos, i));
  halos.setPointAt(sources.length, STAR.clone().multiplyScalar(STAR_DISTANCE), 0.15 * STAR_DISTANCE, 0.0316 * STAR_DISTANCE);
  halos.setColorAt(sources.length, new Color(1, 0.85, 0.65).multiplyScalar(0.5));
  return halos;
}
