import { MeshBVH, SAH } from "three-mesh-bvh";
import { BufferAttribute, BufferGeometry } from "three/webgpu";

/** The depth of the BVH's deepest leaf at most, the root at depth 0, which the traversal's stack covers. */
export const DEPTH = 40;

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
  order: Uint16Array | Uint32Array;
}

/** A BVH over `triangles`, nine coordinates each, split by the surface area heuristic. */
export function bvhOf(triangles: Float32Array): BVH {
  const geometry = new BufferGeometry().setAttribute("position", new BufferAttribute(triangles, 3));
  // Leaves of 4 triangles trace faster than of the library's default 10.
  const bvh = new MeshBVH(geometry, { strategy: SAH, targetLeafSize: 4, maxDepth: DEPTH, indirect: true });
  const { roots, indirectBuffer: order } = MeshBVH.serialize(bvh, { cloneBuffers: false });
  if (!order) throw new Error("@drawcall/mesh: the BVH holds no triangle order");
  // A leaf counts its triangles in 16 bits, which a leaf of more, such as of many coincident triangles, overflows.
  const words = new Uint32Array(roots[0]);
  let held = 0;
  for (let i = 7; i < words.length; i += 8) if (words[i] >>> 16 === 0xffff) held += words[i] & 0xffff;
  if (held !== order.length)
    throw new Error(
      "@drawcall/mesh: the occluders' triangles crowd one spot too densely for the bake's BVH, over 65535 of them, such as many coincident copies of a face",
    );
  const ordered = new Float32Array(triangles.length);
  order.forEach((t, i) => ordered.set(triangles.subarray(9 * t, 9 * t + 9), 9 * i));
  return { nodes: roots[0], triangles: ordered, order };
}
