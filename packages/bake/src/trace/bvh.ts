import { BufferAttribute, BufferGeometry } from "three";
import { MeshBVH, SAH } from "three-mesh-bvh";

/**
 * A bounding volume hierarchy over triangles in three-mesh-bvh's packed layout, eight 32-bit words per node, depth
 * first: its box, min x, y, z, max x, y, z, then for an inner node its right child's offset from it and its split axis,
 * the left child following it, or for a leaf its first triangle, then its triangle count in the low 16 bits and 0xffff
 * in the high.
 */
export interface BVH {
  nodes: ArrayBuffer;
  /** The triangles in leaf order, nine coordinates each. */
  triangles: Float32Array<ArrayBuffer>;
  /** Per triangle in leaf order, the triangle of the input it is. */
  order: Uint32Array;
}

/** A BVH over `triangles`, nine coordinates each, split by the surface area heuristic. */
export function bvhOf(triangles: Float32Array): BVH {
  const geometry = new BufferGeometry().setAttribute("position", new BufferAttribute(triangles, 3));
  const { roots, index } = MeshBVH.serialize(new MeshBVH(geometry, { strategy: SAH, targetLeafSize: 4, verbose: false }), { cloneBuffers: false });
  if (!index) throw new Error("@drawcall/mesh: the BVH holds no triangle order");
  const order = Uint32Array.from({ length: triangles.length / 9 }, (_, i) => index[3 * i] / 3);
  const ordered = new Float32Array(triangles.length);
  order.forEach((t, i) => ordered.set(triangles.subarray(9 * t, 9 * t + 9), 9 * i));
  return { nodes: roots[0], triangles: ordered, order };
}
