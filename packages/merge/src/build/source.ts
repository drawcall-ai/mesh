import {
  BatchedMesh,
  InstancedMesh,
  LOD,
  Line,
  Matrix4,
  Mesh,
  Points,
  SkinnedMesh,
  Sprite,
  type BufferGeometry,
  type Material,
  PointLight,
  SpotLight,
  Triangle,
  Vector3,
  type Object3D,
} from "three/webgpu";
import type { LightData, Probes } from "../data.ts";
import type { ReflectionProbe } from "../probes.ts";

/** One drawn range of a source mesh: a geometry group, or the whole geometry, with its material and placement. */
export interface Piece {
  name: string;
  /** The part of the source it is in, by its index. */
  part: number;
  geometry: BufferGeometry;
  /** The first index (or vertex, without an index) and how many. */
  start: number;
  count: number;
  matrix: Matrix4;
  material: Material;
  castShadow: boolean;
  receiveShadow: boolean;
}

/**
 * Triangles instanced meshes may expand to before merging warns: each copy is stored and drawn whole, so many copies
 * take more memory and download than the draws they save, which an instanced mesh beside the merged mesh keeps.
 */
const INSTANCED = 1_000_000;

/** What a source holds: its visible meshes as pieces, its parts, and what bakes, its lamps and its reflection probes. */
export interface Source {
  pieces: Piece[];
  /** Per part, the name errors give it, and its root's `userData.bake`, unchecked, if any. */
  parts: { name: string; bake: unknown }[];
  lights: LightData[];
  probes: Omit<Probes, "faces">;
}

/**
 * The visible meshes of `source`, one object or a list of parts, as pieces in world space, instanced meshes giving a
 * piece per instance and range; its point and spot lights and reflection probes, to bake.
 */
export function sourceOf(source: Object3D | Object3D[]): Source {
  const roots = Array.isArray(source) ? source : [source];
  const pieces: Piece[] = [];
  const lights: LightData[] = [];
  const probes: Omit<Probes, "faces"> = { boxes: [], positions: [] };
  let instanced = 0;
  const visit = (part: number) => (node: Object3D) => {
    const name = node.name || node.type;
    if (node instanceof Line || node instanceof Points || node instanceof Sprite)
      throw new Error(`@drawcall/mesh: "${name}" is a ${node.type}; only meshes merge`);
    if (node instanceof LOD) throw new Error(`@drawcall/mesh: "${name}" is a LOD, whose levels would all merge; add the level to draw`);
    if (node instanceof PointLight || node instanceof SpotLight) return void lights.push(lightOf(node));
    if (isProbe(node)) {
      if (node.box.isEmpty()) throw new Error(`@drawcall/mesh: reflection probe "${name}" has an empty box`);
      const parent = node.parent?.matrixWorld ?? new Matrix4();
      const box = node.box.clone().applyMatrix4(parent);
      const position = new Vector3().setFromMatrixPosition(node.matrixWorld);
      if (!box.containsPoint(position)) throw new Error(`@drawcall/mesh: reflection probe "${name}" stands outside its box`);
      probes.boxes.push([...box.min.toArray(), ...box.max.toArray()]);
      probes.positions.push(position.toArray());
      return;
    }
    if ("isLight" in node || "isCamera" in node)
      throw new Error(
        `@drawcall/mesh: "${name}" is a ${node.type}; only point and spot lights bake: add the sun, hemisphere, ambient and other lights, and cameras beside the merged mesh, whose AO dims the scene's ambient and hemisphere lights and environment`,
      );
    if (!(node instanceof Mesh)) return;
    if (node instanceof SkinnedMesh || node.morphTargetInfluences?.length)
      throw new Error(`@drawcall/mesh: "${name}" is skinned or morphed; only static meshes merge`);
    if (node instanceof BatchedMesh) throw new Error(`@drawcall/mesh: "${name}" is a BatchedMesh; add its geometries as meshes`);
    if (node instanceof InstancedMesh && node.instanceColor) throw new Error(`@drawcall/mesh: "${name}" has instance colours, which do not merge`);
    const matrices =
      node instanceof InstancedMesh
        ? Array.from({ length: node.count }, (_, i) => node.getMatrixAt(i, new Matrix4()).premultiply(node.matrixWorld))
        : [node.matrixWorld.clone()];
    const geometry = node.geometry;
    const total = geometry.index?.count ?? geometry.getAttribute("position").count;
    const first = geometry.drawRange.start,
      end = Math.min(total, first + geometry.drawRange.count);
    // three draws a geometry's groups only for an array of materials, and draws nothing of one without groups.
    const ranges = Array.isArray(node.material) ? geometry.groups : [{ start: 0, count: total, materialIndex: 0 }];
    for (const matrix of matrices)
      for (const range of ranges) {
        const start = Math.max(first, range.start),
          count = Math.min(end, range.start + range.count) - start,
          materialIndex = range.materialIndex;
        if (count <= 0) continue;
        // three draws a group only with a visible material of its own.
        const material = Array.isArray(node.material) ? (materialIndex === undefined ? undefined : node.material[materialIndex]) : node.material;
        if (!material?.visible) continue;
        if (node instanceof InstancedMesh) instanced += count / 3;
        pieces.push({
          name,
          part,
          geometry,
          start,
          count,
          matrix,
          material,
          castShadow: node.castShadow,
          receiveShadow: node.receiveShadow,
        });
      }
  };
  roots.forEach((root, part) => {
    for (let node: Object3D | null = root; node; node = node.parent)
      if (roots.indexOf(node) !== (node === root ? part : -1))
        throw new Error(`@drawcall/mesh: part ${part} is also part ${roots.indexOf(node)} or inside it; give each object once`);
    root.updateWorldMatrix(true, true);
    root.traverseVisible(visit(part));
  });
  if (instanced > INSTANCED)
    console.warn(
      `@drawcall/mesh: instanced meshes expand to ${Math.round(instanced).toLocaleString("en-US")} triangles in the merged mesh; keep large sets of instances as instanced meshes beside it`,
    );
  const parts = roots.map((root, part) => ({
    name: Array.isArray(source) ? `part ${part}${root.name && ` "${root.name}"`}` : "the source",
    bake: root.userData.bake,
  }));
  return { pieces, parts, lights, probes };
}

/** `light` in world space, as a bake traces it, its size, if any, its `userData.size`. */
function lightOf(light: PointLight | SpotLight): LightData {
  const name = light.name || `${light.type} ${light.uuid}`;
  const size: unknown = light.userData.size ?? null;
  if (size !== null && !(typeof size === "number" && size >= 0 && Number.isFinite(size)))
    throw new Error(`@drawcall/mesh: lamp "${name}" has userData.size ${JSON.stringify(size)}; give how far across it is, in the scene's units`);
  const position = new Vector3().setFromMatrixPosition(light.matrixWorld);
  const spot = light instanceof SpotLight;
  if (spot) light.target.updateMatrixWorld();
  const direction = spot ? new Vector3().setFromMatrixPosition(light.target.matrixWorld).sub(position).normalize() : new Vector3();
  return {
    name,
    position: position.toArray(),
    color: light.color.clone().multiplyScalar(light.intensity).toArray(),
    distance: light.distance,
    decay: light.decay,
    direction: direction.toArray(),
    cone: spot ? [Math.cos(light.angle), Math.cos(light.angle * (1 - light.penumbra))] : [-2, -1],
    size,
  };
}

/** The first index (or vertex) of each of `piece`'s triangles. */
export const trianglesOf = ({ start, count }: Piece): number[] => Array.from({ length: Math.floor(count / 3) }, (_, t) => start + 3 * t);

/** Whether `node` is a reflection probe, of whichever copy of this package the source imported it from. */
const isProbe = (node: Object3D): node is ReflectionProbe => Reflect.get(node, "isReflectionProbe") === true;

/** `piece`'s triangle of first index `first` as `triangle`, in world space. */
export function triangleOf({ geometry, matrix }: Piece, first: number, triangle: Triangle): Triangle {
  const index = geometry.index;
  const [a, b, c] = [0, 1, 2].map((k) => index?.getX(first + k) ?? first + k);
  triangle.setFromAttributeAndIndices(geometry.getAttribute("position"), a, b, c);
  for (const corner of [triangle.a, triangle.b, triangle.c]) corner.applyMatrix4(matrix);
  return triangle;
}
