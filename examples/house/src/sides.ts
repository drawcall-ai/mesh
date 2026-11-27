import { BufferAttribute, BufferGeometry, Group, Mesh, Vector3, type Material, type Object3D } from "three/webgpu";
import { heights, wallThickness, type HouseParams } from "../public/suburban-house/params.ts";

/**
 * The faces of the house's outside, `building`, seen from inside, or else those seen from outside: the room-facing
 * faces of its window and door frames, sills and reveals, in the inner half of its walls or reaching into the rooms,
 * go with the rooms, which their AO then sees; the rest, the walls' own inner faces of `wall` included, which the
 * rooms' cover, stay outside.
 */
export function facesSeenFrom(building: Object3D, p: HouseParams, wall: Material, inside: boolean): Group {
  const { eave } = heights(p);
  const [halfWidth, halfDepth] = [p.width / 2, p.depth / 2];
  /** Whether the triangle at `centre` facing `normal` is seen from inside. */
  const seenInside = (centre: Vector3, normal: Vector3, material: Material) => {
    const [toX, toZ] = [halfWidth - Math.abs(centre.x), halfDepth - Math.abs(centre.z)];
    // Into the wall from its outer face, and that face's outward normal.
    const depth = Math.min(toX, toZ);
    const outward = toX < toZ ? new Vector3(Math.sign(centre.x), 0, 0) : new Vector3(0, 0, Math.sign(centre.z));
    const facing = normal.dot(outward);
    if (centre.y > eave || depth < wallThickness / 2 || depth > wallThickness + 0.12 || facing > 0.5) return false;
    return !(material === wall && facing < -0.9);
  };
  building.updateMatrixWorld(true);
  const group = new Group();
  building.traverse((node) => {
    if (!(node instanceof Mesh) || Array.isArray(node.material)) return;
    const geometry: BufferGeometry = node.geometry.clone().applyMatrix4(node.matrixWorld);
    const position = geometry.getAttribute("position");
    const index = geometry.index?.array ?? Uint32Array.from({ length: position.count }, (_, v) => v);
    // The kept triangles' corners, each vertex once, in the order first used.
    const used = new Map<number, number>();
    const kept: number[] = [];
    const [a, b, c, centre, normal] = [new Vector3(), new Vector3(), new Vector3(), new Vector3(), new Vector3()];
    for (let t = 0; t < index.length; t += 3) {
      a.fromBufferAttribute(position, index[t]);
      b.fromBufferAttribute(position, index[t + 1]);
      c.fromBufferAttribute(position, index[t + 2]);
      centre.copy(a).add(b).add(c).divideScalar(3);
      normal.subVectors(c, b).cross(a.clone().sub(b)).normalize();
      if (seenInside(centre, normal, node.material) !== inside) continue;
      for (let q = 0; q < 3; q++) {
        if (!used.has(index[t + q])) used.set(index[t + q], used.size);
        kept.push(used.get(index[t + q]) ?? 0);
      }
    }
    if (!kept.length) return;
    const part = new BufferGeometry().setIndex(kept);
    for (const [name, attribute] of Object.entries(geometry.attributes)) {
      const { itemSize, array } = attribute;
      if (!(array instanceof Float32Array)) throw new Error(`house: ${node.name}'s ${name} is not 32-bit floats`);
      const values = new Float32Array(used.size * itemSize);
      for (const [from, to] of used) values.set(array.subarray(from * itemSize, (from + 1) * itemSize), to * itemSize);
      part.setAttribute(name, new BufferAttribute(values, itemSize));
    }
    const mesh = new Mesh(part, node.material);
    mesh.name = node.name;
    mesh.castShadow = node.castShadow;
    mesh.receiveShadow = node.receiveShadow;
    group.add(mesh);
  });
  return group;
}
