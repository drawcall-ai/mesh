import * as THREE from "three/webgpu";

/** A rectangular hole in a wall, in the wall's local frame (x along the wall, y up). */
export interface Opening {
  x: number;
  y: number;
  w: number;
  h: number;
}

/**
 * A wall slab with openings: its outer face lies at z = 0 facing +z, the inner face at
 * z = -thickness. The inner face is dropped: the rooms behind it close themselves with walls of their own. Its outer
 * face, its openings' reveals and its edges, such as its ends at the house's corners.
 */
export function wallSlab(outline: THREE.Vector2[], openings: Opening[], thickness: number): THREE.BufferGeometry {
  const shape = new THREE.Shape(outline);
  for (const o of openings) {
    shape.holes.push(
      new THREE.Path([
        new THREE.Vector2(o.x - o.w / 2, o.y),
        new THREE.Vector2(o.x + o.w / 2, o.y),
        new THREE.Vector2(o.x + o.w / 2, o.y + o.h),
        new THREE.Vector2(o.x - o.w / 2, o.y + o.h),
      ]),
    );
  }
  const g = new THREE.ExtrudeGeometry(shape, { depth: thickness, bevelEnabled: false });
  g.translate(0, 0, -thickness);
  return withoutBack(g);
}

/** The triangles of a non-indexed geometry that do not face back, along -z. */
function withoutBack(g: THREE.BufferGeometry): THREE.BufferGeometry {
  const normal = g.getAttribute("normal");
  const out = new THREE.BufferGeometry();
  for (const name of ["position", "normal", "uv"]) {
    const a = g.getAttribute(name);
    const kept: number[] = [];
    for (let tri = 0; tri < normal.count / 3; tri++)
      if (normal.getZ(tri * 3) > -0.5) kept.push(...a.array.subarray(tri * 3 * a.itemSize, (tri + 1) * 3 * a.itemSize));
    out.setAttribute(name, new THREE.Float32BufferAttribute(kept, a.itemSize));
  }
  return out;
}
