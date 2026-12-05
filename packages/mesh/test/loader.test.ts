import { mkdtemp, readFile, readdir, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { NO_PROBE } from "@drawcall/merge";
import { CachedMeshLoader, MergedMaterial, ReflectionProbe, type MergedMesh } from "@drawcall/mesh";
import {
  Box3,
  BoxGeometry,
  DataTexture,
  Group,
  Mesh,
  MeshStandardMaterial,
  PlaneGeometry,
  PointLight,
  SRGBColorSpace,
  Vector3,
  type BufferGeometry,
  type Object3D,
} from "three/webgpu";
import { afterAll, beforeAll, expect, test } from "vitest";

const cwd = process.cwd();
let directory = "";
beforeAll(async () => {
  directory = await mkdtemp(join(tmpdir(), "mesh-"));
  process.chdir(directory);
});
afterAll(async () => {
  process.chdir(cwd);
  await rm(directory, { recursive: true, force: true });
});
const saved = async () => {
  const cache = join(directory, "public/_cache");
  return Promise.all((await readdir(cache).catch(() => [])).sort().map(async (name) => [name, (await stat(join(cache, name))).mtimeMs]));
};

/** The cache plugin tags each function a load passes inline with its identity; tests stand in for it. */
const inline = <T extends object>(fn: T, id: string): T => Object.assign(fn, { [Symbol.for("@drawcall/cache.function")]: id });
/**
 * A source, of one object or with `list`, of parts, to load under the identity of one stored before: reading what was
 * stored must not run it.
 */
function unrun(id: string): () => Object3D;
function unrun(id: string, list: "list"): () => Object3D[];
function unrun(id: string): () => never {
  return inline(() => {
    throw new Error("the stored mesh was built again");
  }, id);
}

/** A textured box on a ground, of two materials. */
function scene(): Group {
  const map = new DataTexture(new Uint8Array([200, 80, 60, 255, 120, 40, 30, 255, 120, 40, 30, 255, 200, 80, 60, 255]), 2, 2);
  map.colorSpace = SRGBColorSpace;
  map.needsUpdate = true;
  const ground = new Mesh(new PlaneGeometry(4, 4).rotateX(-Math.PI / 2), new MeshStandardMaterial({ name: "ground" }));
  const box = new Mesh(new BoxGeometry(0.5, 0.5, 0.5).translate(0, 0.25, 0), new MeshStandardMaterial({ name: "brick", map }));
  return new Group().add(ground, box);
}

const triangles = (geometry: BufferGeometry) => (geometry.index?.count ?? 0) / 3;
/** Each triangle's centre in the world and its probe, in the order of their centres, since storing may reorder triangles. */
const probes = (mesh: Mesh) => {
  const { index } = mesh.geometry;
  const [position, probe] = [mesh.geometry.getAttribute("position"), mesh.geometry.getAttribute("probe")];
  if (!index || !probe) return null;
  mesh.updateWorldMatrix(true, false);
  const corner = new Vector3();
  const found = Array.from({ length: index.count / 3 }, (_, t) => {
    const centre = new Vector3();
    for (let k = 0; k < 3; k++) centre.add(corner.fromBufferAttribute(position, index.getX(t * 3 + k)));
    const at = centre
      .divideScalar(3)
      .applyMatrix4(mesh.matrixWorld)
      .toArray()
      .map((v) => Math.round(v * 1000) / 1000 + 0);
    return [`${at}`, probe.getX(index.getX(t * 3))] as const;
  });
  return found.sort(([a], [b]) => a.localeCompare(b));
};
const shape = (merged: MergedMesh) => ({
  materials: merged.materials,
  meshes: merged.children.map((child) =>
    child instanceof Mesh ? [child.material.type, triangles(child.geometry), child.geometry.hasAttribute("bakedUv"), probes(child)] : [],
  ),
  occluded: merged.occlusion !== null,
  lit: merged.irradiance !== null,
});

test("stores a merged mesh as a glTF, its binary file and each texture's image file apart, and reads back the draws it built", async () => {
  const before = (await saved()).length;
  const built = await new CachedMeshLoader().loadAsync({ source: inline(() => scene(), "stored") });
  const entries = await saved();
  // The JSON, the binary file and the brick's map; the plain ground and the textured brick draw apart.
  expect(entries).toHaveLength(before + 3);
  expect(built.children).toHaveLength(2);
  // Under the same identity, the cache key.
  const read = await new CachedMeshLoader().loadAsync({ source: unrun("stored") });
  expect(await saved()).toEqual(entries);
  expect(shape(read)).toEqual(shape(built));
});

test("reads stored meshes at once, more textures than a round of the encoder they share takes, and again once they let it go", async () => {
  const built = await new CachedMeshLoader().loadAsync({ source: inline(() => scene(), "shared") });
  const reads = () => Promise.all(Array.from({ length: 10 }, () => new CachedMeshLoader().loadAsync({ source: unrun("shared") })));
  for (const read of [...(await reads()), ...(await reads())]) expect(shape(read)).toEqual(shape(built));
});

test("bakes AO into a map over the merged mesh, stored apart from the mesh without it, and reads it back", async () => {
  const plain = await new CachedMeshLoader().loadAsync({ source: inline(() => scene(), "ao") });
  const before = (await saved()).length;
  const baked = await new CachedMeshLoader().loadAsync({ source: inline(() => scene(), "ao"), bake: { ao: true } });
  const entries = await saved();
  // The JSON, the binary file, which holds the occlusion map, the brick's map and the bent directions.
  expect(entries).toHaveLength(before + 4);
  // The same bake under its options spelled out reads what it stored.
  const read = await new CachedMeshLoader().loadAsync({
    source: unrun("ao"),
    bake: { unit: 1, density: 25, ao: true, emissive: false, resolution: 128 },
  });
  expect(await saved()).toEqual(entries);
  expect(shape(read)).toEqual(shape(baked));
  const total = (merged: MergedMesh) => merged.children.reduce((sum, child) => sum + (child instanceof Mesh ? triangles(child.geometry) : 0), 0);
  for (const mesh of baked.children) {
    if (!(mesh instanceof Mesh && mesh.material instanceof MergedMaterial)) throw new Error("the merged mesh draws no table");
    expect(mesh.geometry.getAttribute("bakedUv").count).toBe(mesh.geometry.getAttribute("position").count);
  }
  expect(baked.occlusion).not.toBeNull();
  expect(plain.occlusion).toBeNull();
  // The map carries AO, so the triangles stay the merge's.
  expect(total(baked)).toBe(total(plain));
  expect(baked.materials).toEqual(plain.materials);
});

test("bakes the source's lights into a light map and its reflection probes into cubemaps, and reads them back", async () => {
  /** The scene lit by a lamp, with a probe over each back quarter: the box's triangles take both, the ground's front one neither. */
  const lit = () => {
    const lamp = new PointLight("white", 2, 0, 2);
    lamp.position.set(1, 1.5, 0);
    const quarters = [-2, 0].map((x) => new ReflectionProbe(new Box3(new Vector3(x, 0, -2), new Vector3(x + 2, 2, 0))));
    return scene().add(lamp, ...quarters);
  };
  const before = (await saved()).length;
  const baked = await new CachedMeshLoader().loadAsync({ source: inline(lit, "lit"), bake: { resolution: 32 } });
  const taken = baked.children.flatMap((mesh) => (mesh instanceof Mesh ? (probes(mesh) ?? []).map(([, probe]) => probe) : []));
  expect(new Set(taken)).toEqual(new Set([0, 1, NO_PROBE]));
  const entries = await saved();
  // The JSON, the binary file, which holds the light map and the cubemaps, and the brick's map.
  expect(entries).toHaveLength(before + 3);
  const read = await new CachedMeshLoader().loadAsync({ source: unrun("lit"), bake: { resolution: 32 } });
  expect(await saved()).toEqual(entries);
  expect(shape(read)).toEqual(shape(baked));
  expect(read.irradiance).not.toBeNull();
  expect(read.occlusion).toBeNull();
  // The lights baked leave the merged mesh, which holds only its draws.
  expect(read.children.every((child) => child instanceof Mesh)).toBe(true);
});

test("bakes what glows, where asked, into a light map without any lamp", async () => {
  // A panel glowing down over the scene.
  const glowing = () => {
    const panel = new Mesh(new PlaneGeometry(1, 1).rotateX(Math.PI / 2).translate(0, 1, 0), new MeshStandardMaterial({ emissive: "white" }));
    return scene().add(panel);
  };
  const baked = await new CachedMeshLoader().loadAsync({ source: inline(glowing, "glowing"), bake: { emissive: true } });
  expect(baked.irradiance).not.toBeNull();
  expect(baked.occlusion).toBeNull();
  const plain = await new CachedMeshLoader().loadAsync({ source: inline(glowing, "glowing") });
  expect(plain.irradiance).toBeNull();
});

test("merges a mesh per part of a list, baked at once, holding in each what its userData.bake asks for, and reads them back", async () => {
  // The ground without the lamp's light, and the box with the lamp.
  const parts = () => {
    const [ground, box] = scene().children;
    const lamp = new PointLight("white", 2, 0, 2);
    lamp.position.set(1, 1.5, 0);
    ground.userData.bake = { light: false };
    return [ground, new Group().add(box, lamp)];
  };
  const before = (await saved()).length;
  const built = await new CachedMeshLoader().loadAsync({ source: inline(parts, "parts"), bake: { ao: true } });
  const [ground, box] = built;
  expect([ground.occlusion !== null, ground.irradiance !== null]).toEqual([true, false]);
  expect([box.occlusion !== null, box.irradiance !== null]).toEqual([true, true]);
  const drawn = (merged: MergedMesh) => merged.children.map((child) => (child instanceof Mesh ? triangles(child.geometry) : 0));
  expect([drawn(ground), drawn(box)]).toEqual([[2], [12]]);
  // One table for both.
  expect(ground.materials).toBe(box.materials);
  const entries = await saved();
  // The JSON, the binary file, which holds both baked maps, the brick's map, and each baked map's bent directions.
  expect(entries).toHaveLength(before + 5);
  const read = await new CachedMeshLoader().loadAsync({ source: unrun("parts", "list"), bake: { ao: true } });
  expect(await saved()).toEqual(entries);
  expect(read.map(shape)).toEqual(built.map(shape));
  // A list of one is still a list.
  expect(await new CachedMeshLoader().loadAsync({ source: inline(() => [scene()], "listed") })).toHaveLength(1);
  const misspelt = () => [Object.assign(scene(), { name: "garden", userData: { bake: { lights: false } } })];
  await expect(new CachedMeshLoader().loadAsync({ source: inline(misspelt, "misspelt"), bake: { ao: true } })).rejects.toThrow(
    /part 0 "garden"'s userData\.bake has no option "lights"/,
  );
});

test("stores byte-identical entries for the same source", async () => {
  const cache = join(directory, "public/_cache");
  // Two probes, whose cubemaps' levels encode at once.
  const probed = () => {
    const probes = [-2, 0].map((x) => new ReflectionProbe(new Box3(new Vector3(x, 0, -2), new Vector3(x + 2, 2, 2))));
    return scene().add(...probes);
  };
  const entries = async () => {
    await rm(cache, { recursive: true, force: true });
    await new CachedMeshLoader().loadAsync({ source: inline(probed, "same"), bake: { ao: true, resolution: 16 } });
    return Promise.all((await readdir(cache)).sort().map((name) => readFile(join(cache, name))));
  };
  const first = await entries();
  expect(first).toHaveLength(4);
  expect(await entries()).toEqual(first);
});
