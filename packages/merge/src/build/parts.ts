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
  Vector3,
  type Object3D,
} from "three/webgpu";
import type { LightData, Probes } from "../data.ts";
import type { ReflectionProbe } from "../probes.ts";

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

/**
 * Triangles instanced meshes may expand to before merging warns: each copy is stored and drawn whole, so many copies
 * take more memory and download than the draws they save, which an instanced mesh beside the merged mesh keeps.
 */
const INSTANCED = 1_000_000;

/** What a source holds: its visible meshes as parts, and what bakes, its lamps and its reflection probes. */
export interface Source {
  parts: Part[];
  lights: LightData[];
  probes: Omit<Probes, "faces">;
}

/**
 * The visible meshes of `object` as parts in world space, instanced meshes giving a part per instance and range; its
 * point and spot lights and its reflection probes, to bake.
 */
export function partsOf(object: Object3D): Source {
  object.updateMatrixWorld(true);
  const parts: Part[] = [];
  const lights: LightData[] = [];
  const probes: Omit<Probes, "faces"> = { boxes: [], positions: [] };
  let instanced = 0;
  object.traverseVisible((node) => {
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
  if (instanced > INSTANCED)
    console.warn(
      `@drawcall/mesh: instanced meshes expand to ${Math.round(instanced).toLocaleString("en-US")} triangles in the merged mesh; keep large sets of instances as instanced meshes beside it`,
    );
  return { parts, lights, probes };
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

/** The first index (or vertex) of each of `part`'s triangles. */
export const trianglesOf = ({ start, count }: Part): number[] => Array.from({ length: Math.floor(count / 3) }, (_, t) => start + 3 * t);

/**
 * How far past its box a triangle still takes a probe, as a share of the box's smallest side: the walls, floor and
 * ceiling of a room lie on its box, and its windows' frames and glass in the wall's thickness beyond it.
 */
const MARGIN = 0.25;

/**
 * `part`'s triangles, by their first index, by the reflection probe of `boxes` they lie in, or null for those in none:
 * the probe of the box nearest a triangle's centre, within the box's margin; a box that holds it is 0 away, so that a
 * window between two rooms takes the nearer's.
 */
export function trianglesByProbe(part: Part, boxes: number[][]): Map<number | null, number[]> {
  const { geometry, matrix } = part;
  const position = geometry.getAttribute("position");
  const index = geometry.index;
  const byProbe = new Map<number | null, number[]>();
  const corner = new Vector3();
  const centre = new Vector3();
  for (const first of trianglesOf(part)) {
    centre.set(0, 0, 0);
    for (let k = 0; k < 3; k++) centre.add(corner.fromBufferAttribute(position, index ? index.getX(first + k) : first + k));
    centre.divideScalar(3).applyMatrix4(matrix);
    let probe: number | null = null;
    let nearest = Infinity;
    boxes.forEach((box, i) => {
      const away = Math.hypot(...[0, 1, 2].map((k) => Math.max(box[k] - centre.getComponent(k), centre.getComponent(k) - box[k + 3], 0)));
      const margin = MARGIN * Math.min(box[3] - box[0], box[4] - box[1], box[5] - box[2]);
      if (away > margin || away >= nearest) return;
      probe = i;
      nearest = away;
    });
    const triangles = byProbe.get(probe);
    if (triangles) triangles.push(first);
    else byProbe.set(probe, [first]);
  }
  return byProbe;
}

/** Whether `node` is a reflection probe, of whichever copy of this package the source imported it from. */
const isProbe = (node: Object3D): node is ReflectionProbe => Reflect.get(node, "isReflectionProbe") === true;
