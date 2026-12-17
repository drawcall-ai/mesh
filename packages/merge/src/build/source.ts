import {
  BatchedMesh,
  InstancedMesh,
  LOD,
  Line,
  Matrix3,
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
import type { LightData, PortalData, Probes } from "../data.ts";
import type { SkyPortal } from "../portals.ts";
import type { ReflectionProbe } from "../probes.ts";

/** One drawn range of a source mesh: a geometry group, or the whole geometry, with its material and placement. */
export interface Piece {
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

/** What a source holds: its visible meshes as pieces, and what bakes, its lamps, its sky portals and its reflection probes. */
export interface Source {
  pieces: Piece[];
  lights: LightData[];
  portals: PortalData[];
  probes: Omit<Probes, "faces">;
}

/**
 * The visible meshes of `object` as pieces in world space, instanced meshes giving a piece per instance and range; its
 * point and spot lights, its sky portals and its reflection probes, to bake.
 */
export function sourceOf(object: Object3D): Source {
  object.updateWorldMatrix(true, true);
  const pieces: Piece[] = [];
  const lights: LightData[] = [];
  const portals: PortalData[] = [];
  const probes: Omit<Probes, "faces"> = { boxes: [], positions: [] };
  let instanced = 0;
  object.traverseVisible((node) => {
    const name = node.name || node.type;
    if (node instanceof Line || node instanceof Points || node instanceof Sprite)
      throw new Error(`@drawcall/mesh: "${name}" is a ${node.type}; only meshes merge`);
    if (node instanceof LOD) throw new Error(`@drawcall/mesh: "${name}" is a LOD, whose levels would all merge; add the level to draw`);
    if (node instanceof PointLight || node instanceof SpotLight) return void lights.push(lightOf(node));
    if (isPortal(node)) return void portals.push(portalOf(node));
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
  return { pieces, lights, portals, probes };
}

/** `portal`'s rectangle in world space, which fails on one without area. */
function portalOf(portal: SkyPortal): PortalData {
  const center = new Vector3().setFromMatrixPosition(portal.matrixWorld);
  const linear = new Matrix3().setFromMatrix4(portal.matrixWorld);
  const u = new Vector3(portal.width / 2, 0, 0).applyMatrix3(linear);
  const v = new Vector3(0, portal.height / 2, 0).applyMatrix3(linear);
  if (!(u.clone().cross(v).lengthSq() > 0))
    throw new Error(`@drawcall/mesh: sky portal "${portal.name || portal.uuid}" has no area; give it a width and height`);
  return { center: center.toArray(), u: u.toArray(), v: v.toArray() };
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

/** Whether `node` is a sky portal, of whichever copy of this package the source imported it from. */
const isPortal = (node: Object3D): node is SkyPortal => Reflect.get(node, "isSkyPortal") === true;

/** Whether `node` is a reflection probe, of whichever copy of this package the source imported it from. */
const isProbe = (node: Object3D): node is ReflectionProbe => Reflect.get(node, "isReflectionProbe") === true;
