import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { Group, InstancedMesh, Matrix4, Mesh, Quaternion, Vector3, type LoadingManager, type Object3D } from "three/webgpu";

// Imported models around the house and in its rooms, as glTF files: scans from Poly Haven (CC0,
// https://polyhaven.com), most through the Drawcall Market. The tree is Poly Haven's tree_small_02, its leaves
// simplified to 6 % with gltfpack and its textures embedded.

/**
 * A model's file under public/models/, and where it stands: x, z, turn about y in radians, on the floor at `y`,
 * scaled by `scale`.
 */
interface Placement {
  file: string;
  at: [x: number, z: number, turn: number][];
  y?: number;
  scale?: number;
  /** Placements given as one instanced mesh per mesh of the model rather than as copies. */
  instanced?: boolean;
  /** Only the node of this name, for a file of several models. */
  node?: string;
  /** In a room, rather than the garden. */
  inside?: boolean;
}

/** The ground floor's rooms' floor. */
const FLOOR = 0.5;

const PLACEMENTS: Placement[] = [
  { file: "small-tree/small_tree.glb", at: [[-9.5, 3, 0.4]] },
  {
    file: "undergrowth-shrub/shrub_04.glb",
    at: [
      [-8.4, 4.4, 0.3],
      [-10.6, 2.1, 2.1],
      [-9.2, 1.6, 4],
    ],
    instanced: true,
  },
  {
    file: "shrub/shrub_02_a.glb",
    at: [
      [-4.1, 5.6, 0],
      [3.1, 5.6, 2.2],
    ],
    instanced: true,
  },
  {
    file: "shrub/shrub_02_c.glb",
    at: [
      [-2.4, 5.7, 1.3],
      [4.6, 5.8, 4.1],
    ],
    instanced: true,
  },
  { file: "covered-car/covered_car.glb", at: [[8.2, 6.2, 0.08]] },
  { file: "metal-trash-can/metal_trash_can.glb", at: [[6.1, 1.6, -1.4]] },
  { file: "picnic-table/wooden_picnic_table.glb", at: [[-7.2, 9.4, 1.2]] },
  { file: "painted-wooden-bench/painted_wooden_bench.glb", at: [[-12.2, 5.6, 1.9]] },
  { file: "garden-gnome/garden_gnome_1k.gltf", at: [[-3.2, 6.6, 0.5]] },
  // A tall plant in the living room's window, and a small one by the front steps.
  { file: "potted-plant/potted_plant_02_1k.gltf", at: [[-3.1, 3.8, 0.6]], y: FLOOR, scale: 1.5, inside: true },
  { file: "calathea/calathea_orbifolia_01_1k.gltf", node: "calathea_orbifolia_01_b", at: [[1.15, 5.5, -0.4]] },
];

/** The rooms' models, `inside`, or else the garden's, placed, their textures loaded through `manager`. */
export async function garden(manager: LoadingManager, folder: URL, inside: boolean): Promise<Group> {
  const loader = new GLTFLoader(manager).setMeshoptDecoder(MeshoptDecoder);
  const group = new Group();
  group.name = "garden";
  const models = await Promise.all(
    PLACEMENTS.filter((placement) => (placement.inside ?? false) === inside).map(
      async (placement) => [placement, (await loader.loadAsync(new URL(placement.file, folder).href)).scene] as const,
    ),
  );
  for (const [{ at, y = 0, scale = 1, instanced, node }, scene] of models) {
    const model = node ? scene.getObjectByName(node) : scene;
    if (!model) throw new Error(`garden: no node ${node}`);
    model.traverse((child) => {
      child.castShadow = child.receiveShadow = true;
    });
    const poses = at.map(([x, z, turn]) =>
      new Matrix4().compose(new Vector3(x, y, z), new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), turn), new Vector3(scale, scale, scale)),
    );
    if (instanced) group.add(...instancesOf(model, poses));
    else for (const pose of poses) group.add(placed(model.clone(), pose));
  }
  return group;
}

function placed(object: Object3D, pose: Matrix4): Object3D {
  object.applyMatrix4(pose);
  return object;
}

/** An instanced mesh per mesh of `model`, an instance per pose, each mesh keeping its place in the model. */
function instancesOf(model: Object3D, poses: Matrix4[]): InstancedMesh[] {
  model.updateMatrixWorld(true);
  const meshes: InstancedMesh[] = [];
  model.traverse((child) => {
    if (!(child instanceof Mesh)) return;
    const mesh = new InstancedMesh(child.geometry, child.material, poses.length);
    poses.forEach((pose, i) => mesh.setMatrixAt(i, pose.clone().multiply(child.matrixWorld)));
    mesh.name = child.name;
    mesh.castShadow = mesh.receiveShadow = true;
    meshes.push(mesh);
  });
  return meshes;
}
