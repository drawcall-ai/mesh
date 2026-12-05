import { BatchedMesh, BufferAttribute, BufferGeometry, Group, InstancedMesh, Mesh, SkinnedMesh, Triangle, type Object3D } from "three/webgpu";

/**
 * Copies of the visible meshes of `object` split by `filters` into a group per filter, in order, each holding the
 * triangles that filter is the first to accept, given each `triangle` in `object`'s world space, one object reused for
 * every triangle, and its `mesh`: meshes keeping their material, shadow flags, name, `userData` and world placement,
 * with only the vertices they use. `object` is left as it is: give the groups in its place, or its triangles merge
 * twice. The groups stand in world space: add them as parts, or `attach` them to keep their meshes in place. A filter
 * that accepts none gives an empty group, which fails as a part of its own. Fails on a triangle no filter accepts,
 * which would otherwise be lost: end with `() => true` for the rest.
 *
 * It splits plain meshes of one material, before merging, so that a source can return parts that cut across its
 * objects, such as the window frames' inner faces per room; nodes it cannot keep apart, such as lamps, instanced or
 * multi-material meshes, fail naming them.
 */
export function partition(object: Object3D, filters: ((triangle: Triangle, mesh: Mesh) => boolean)[]): Group[] {
  object.updateWorldMatrix(true, true);
  const groups = filters.map(() => new Group());
  object.traverseVisible((node) => {
    const name = node.name || node.type;
    if (!(node instanceof Mesh)) {
      if (node.type === "Object3D" || node.type === "Group" || node.type === "Scene") return;
      throw new Error(`@drawcall/mesh: partition splits meshes, and "${name}" is a ${node.type}; add it to a part as it is`);
    }
    if (node instanceof InstancedMesh || node instanceof BatchedMesh || node instanceof SkinnedMesh || Object.keys(node.geometry.morphAttributes).length)
      throw new Error(`@drawcall/mesh: partition splits plain meshes, and "${name}" is instanced, batched, skinned or morphed; add it to a part as it is`);
    if (Array.isArray(node.material))
      throw new Error(`@drawcall/mesh: partition splits meshes of one material, and "${name}" has several; make a mesh per material`);
    const { geometry, matrixWorld } = node;
    const index = geometry.index;
    const position = geometry.getAttribute("position");
    const start = geometry.drawRange.start;
    const end = Math.min(index?.count ?? position.count, start + geometry.drawRange.count);
    const taken = filters.map((): number[] => []);
    const triangle = new Triangle();
    for (let first = start; first + 3 <= end; first += 3) {
      const corners = [0, 1, 2].map((k) => index?.getX(first + k) ?? first + k);
      triangle.setFromAttributeAndIndices(position, corners[0], corners[1], corners[2]);
      for (const corner of [triangle.a, triangle.b, triangle.c]) corner.applyMatrix4(matrixWorld);
      const accepting = filters.findIndex((filter) => filter(triangle, node));
      if (accepting < 0)
        throw new Error(
          `@drawcall/mesh: partition's filters accept no triangle of "${name}" with corners ${[triangle.a, triangle.b, triangle.c].map((v) => `(${v.toArray().map((x) => +x.toFixed(3))})`).join(", ")}; end them with \`() => true\` for the rest`,
        );
      taken[accepting].push(...corners);
    }
    taken.forEach((vertices, g) => {
      if (vertices.length) groups[g].add(meshOf(node, vertices));
    });
  });
  return groups;
}

/** A copy of `mesh` in world space drawing the triangles of `vertices`, its geometry holding only those vertices. */
function meshOf(mesh: Mesh, vertices: number[]): Mesh {
  // Each vertex by its new index, in the order the triangles first use them.
  const to = new Map<number, number>();
  const index = vertices.map((vertex) => {
    const known = to.get(vertex);
    if (known !== undefined) return known;
    to.set(vertex, to.size);
    return to.size - 1;
  });
  const used = [...to.keys()];
  const geometry = new BufferGeometry();
  geometry.name = mesh.geometry.name;
  for (const [name, source] of Object.entries(mesh.geometry.attributes)) {
    const attribute = new BufferAttribute(source.array.slice(0, used.length * source.itemSize), source.itemSize, source.normalized);
    used.forEach((vertex, i) => {
      for (let k = 0; k < source.itemSize; k++) attribute.setComponent(i, k, source.getComponent(vertex, k));
    });
    geometry.setAttribute(name, attribute);
  }
  geometry.setIndex(index);
  const copy = new Mesh().copy(mesh, false);
  copy.geometry = geometry;
  copy.matrixAutoUpdate = true;
  mesh.matrixWorld.decompose(copy.position, copy.quaternion, copy.scale);
  copy.updateMatrix();
  // A position, rotation and scale hold no shear, such as a non-uniform scale under a turned parent gives.
  const linear = [0, 1, 2, 4, 5, 6, 8, 9, 10];
  const scale = Math.max(...linear.map((i) => Math.abs(mesh.matrixWorld.elements[i])));
  if (linear.some((i) => Math.abs(copy.matrix.elements[i] - mesh.matrixWorld.elements[i]) > 1e-6 * scale))
    throw new Error(`@drawcall/mesh: partition keeps placements a mesh can hold, and "${mesh.name || mesh.type}" is sheared; scale it where it is not turned`);
  return copy;
}
