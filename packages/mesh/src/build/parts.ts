import { BatchedMesh, InstancedMesh, Matrix4, Mesh, SkinnedMesh, type BufferGeometry, type Material, type Object3D } from "three/webgpu";

/** One drawn range of a source mesh: a geometry group, or the whole geometry, with its material and placement. */
export interface Part {
  name: string;
  geometry: BufferGeometry;
  /** The first index (or vertex, without an index) and how many. */
  start: number;
  count: number;
  matrix: Matrix4;
  material: Material;
  castShadow: boolean;
  receiveShadow: boolean;
}

/** The visible meshes of `object` as parts in world space; instanced meshes give a part per instance and range. */
export function partsOf(object: Object3D): Part[] {
  object.updateMatrixWorld(true);
  const parts: Part[] = [];
  object.traverseVisible((node) => {
    if (!(node instanceof Mesh)) return;
    const name = node.name || node.type;
    if (node instanceof SkinnedMesh || node.morphTargetInfluences?.length)
      throw new Error(`CachedMergedMeshLoader: "${name}" is skinned or morphed; only static meshes merge`);
    if (node instanceof BatchedMesh) throw new Error(`CachedMergedMeshLoader: "${name}" is a BatchedMesh; add its geometries as meshes`);
    if (node instanceof InstancedMesh && node.instanceColor) throw new Error(`CachedMergedMeshLoader: "${name}" has instance colours, which do not merge`);
    const matrices =
      node instanceof InstancedMesh
        ? Array.from({ length: node.count }, (_, i) => node.getMatrixAt(i, new Matrix4()).premultiply(node.matrixWorld))
        : [node.matrixWorld.clone()];
    const geometry = node.geometry;
    // Groups, or the whole geometry, within its draw range, as three draws them.
    const total = geometry.index?.count ?? geometry.getAttribute("position").count;
    const first = geometry.drawRange.start,
      end = Math.min(total, first + geometry.drawRange.count);
    const ranges = geometry.groups.length ? geometry.groups : [{ start: 0, count: total, materialIndex: 0 }];
    for (const matrix of matrices)
      for (const range of ranges) {
        const start = Math.max(first, range.start),
          count = Math.min(end, range.start + range.count) - start,
          materialIndex = range.materialIndex;
        if (count <= 0) continue;
        const material = Array.isArray(node.material) ? node.material[materialIndex ?? 0] : node.material;
        if (!material) throw new Error(`CachedMergedMeshLoader: "${name}" has no material ${materialIndex} for a geometry group`);
        if (!material.visible) continue;
        parts.push({
          name,
          geometry,
          start,
          count,
          matrix,
          material,
          castShadow: node.castShadow,
          receiveShadow: node.receiveShadow,
        });
      }
  });
  return parts;
}
