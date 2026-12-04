import {
  BufferAttribute,
  BufferGeometry,
  Group,
  InterleavedBuffer,
  InterleavedBufferAttribute,
  Mesh,
  Vector3,
  type Box3,
  type Object3D,
  type TypedArray,
} from "three/webgpu";

/**
 * `object`'s meshes split by `boxes`, one child per box, named as it is: the triangles that lie wholly in it, each with
 * its mesh's material and shadow flags, drawn where they were. Triangles in no box are left out.
 */
export function split(object: Object3D, boxes: readonly { name: string; box: Box3 }[]): Group {
  const bins = boxes.map(({ name, box }) => {
    const group = new Group();
    group.name = name;
    return { box, group };
  });
  object.updateMatrixWorld();
  object.traverse((node) => {
    if (!(node instanceof Mesh)) return;
    const { geometry } = node;
    const { index } = geometry;
    if (!index) throw new Error(`split: "${node.name}" has no index`);
    // What a merge never makes, and the split would not keep.
    if (geometry.groups.length || Array.isArray(node.material)) throw new Error(`split: "${node.name}" draws in groups`);
    const position = geometry.getAttribute("position");
    const triangles = new Map<Group, number[]>();
    for (let i = 0; i < index.count; i += 3) {
      const corners = [0, 1, 2].map((k) => new Vector3().fromBufferAttribute(position, index.getX(i + k)).applyMatrix4(node.matrixWorld));
      const bin = bins.find(({ box }) => corners.every((corner) => box.containsPoint(corner)));
      if (!bin) continue;
      const indices = triangles.get(bin.group) ?? [];
      triangles.set(bin.group, indices);
      indices.push(index.getX(i), index.getX(i + 1), index.getX(i + 2));
    }
    for (const [group, indices] of triangles) {
      const mesh = new Mesh(subset(geometry, indices), node.material);
      node.matrixWorld.decompose(mesh.position, mesh.quaternion, mesh.scale);
      mesh.castShadow = node.castShadow;
      mesh.receiveShadow = node.receiveShadow;
      group.add(mesh);
    }
  });
  return new Group().add(...bins.map(({ group }) => group));
}

/**
 * The triangles `indices` of `geometry` as a geometry of their own, with only the vertices they use, which bound them, in
 * the same layout: its interleaved attributes share buffers, as the merged draw's do, within WebGPU's 8 vertex buffers.
 */
function subset(geometry: BufferGeometry, indices: number[]): BufferGeometry {
  // Each vertex numbered in the order the triangles first use it.
  const renumbered = new Map<number, number>();
  const index = indices.map((vertex) => {
    let i = renumbered.get(vertex);
    if (i === undefined) renumbered.set(vertex, (i = renumbered.size));
    return i;
  });
  const used = [...renumbered.keys()];
  const gather = (array: TypedArray, stride: number) => {
    // A fresh array of the same type, filled below.
    const into = array.slice(0, used.length * stride);
    used.forEach((vertex, i) => into.set(array.subarray(vertex * stride, (vertex + 1) * stride), i * stride));
    return into;
  };
  const buffers = new Map<InterleavedBuffer, InterleavedBuffer>();
  const result = new BufferGeometry().setIndex(index);
  for (const name of Object.keys(geometry.attributes)) {
    const attribute = geometry.getAttribute(name);
    if (attribute instanceof InterleavedBufferAttribute) {
      const { data } = attribute;
      const gathered = buffers.get(data) ?? new InterleavedBuffer(gather(data.array, data.stride), data.stride);
      buffers.set(data, gathered);
      result.setAttribute(name, new InterleavedBufferAttribute(gathered, attribute.itemSize, attribute.offset, attribute.normalized));
    } else result.setAttribute(name, new BufferAttribute(gather(attribute.array, attribute.itemSize), attribute.itemSize, attribute.normalized));
  }
  return result;
}
