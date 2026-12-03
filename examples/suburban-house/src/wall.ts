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
 * z = -thickness. The inner face is dropped: glazing is opaque, so nothing sees it. Its outer face and its openings'
 * reveals, then its edges, such as its ends at the house's corners.
 */
export function wallSlab(outline: THREE.Vector2[], openings: Opening[], thickness: number): [THREE.BufferGeometry, THREE.BufferGeometry] {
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
  // Two steps deep, so that each reveal face lies in the outer or the inner half of the wall, seen from outside or inside.
  const g = new THREE.ExtrudeGeometry(shape, { depth: thickness, steps: 2, bevelEnabled: false });
  g.translate(0, 0, -thickness);
  const inOpening = (c: THREE.Vector3) => openings.some((o) => Math.abs(c.x - o.x) <= o.w / 2 + 1e-4 && c.y >= o.y - 1e-4 && c.y <= o.y + o.h + 1e-4);
  const edges = new THREE.ExtrudeGeometry(new THREE.Shape(outline), { depth: thickness, steps: 1, bevelEnabled: false });
  edges.translate(0, 0, -thickness);
  return [keepTriangles(g, (n, c) => n.z > 0.5 || (n.z > -0.5 && inOpening(c))), keepTriangles(edges, (n) => Math.abs(n.z) <= 0.5)];
}

/** The triangles of a non-indexed geometry whose (flat) normal and centre pass the test. */
function keepTriangles(g: THREE.BufferGeometry, test: (normal: THREE.Vector3, centre: THREE.Vector3) => boolean): THREE.BufferGeometry {
  const normal = g.getAttribute("normal");
  const position = g.getAttribute("position");
  const [n, c, p] = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  const out = new THREE.BufferGeometry();
  for (const name of ["position", "normal", "uv"]) {
    const a = g.getAttribute(name);
    const kept: number[] = [];
    for (let tri = 0; tri < normal.count / 3; tri++) {
      c.set(0, 0, 0);
      for (let k = 0; k < 3; k++) c.add(p.fromBufferAttribute(position, tri * 3 + k));
      if (!test(n.fromBufferAttribute(normal, tri * 3), c.divideScalar(3))) continue;
      kept.push(...a.array.subarray(tri * 3 * a.itemSize, (tri + 1) * 3 * a.itemSize));
    }
    out.setAttribute(name, new THREE.Float32BufferAttribute(kept, a.itemSize));
  }
  return out;
}
