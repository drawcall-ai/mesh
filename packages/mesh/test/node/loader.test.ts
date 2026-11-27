import { mkdtemp, readdir, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { CachedMergedMeshLoader, MergedMaterial } from "@drawcall/mesh";
import {
  BatchedMesh,
  LOD,
  Line,
  Mesh,
  MeshStandardMaterial,
  Vector3,
  MeshStandardNodeMaterial,
  SkinnedMesh,
  BoxGeometry,
  Group,
  MeshBasicMaterial,
  type BufferGeometry,
} from "three/webgpu";
import { color } from "three/tsl";
import { afterAll, beforeAll, expect, test } from "vitest";
import { checker, inline, scene } from "../scene.js";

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
  return Promise.all((await readdir(cache)).sort().map(async (name) => [name, (await stat(join(cache, name))).mtimeMs]));
};
const triangles = (geometry: BufferGeometry) => (geometry.index?.count ?? 0) / 3;

test("merges the table's materials into a draw per pipeline state and tangents, and keeps a transparent physical material", async () => {
  const merged = await new CachedMergedMeshLoader().loadAsync({ source: inline(() => scene(), "scene") });
  const meshes = merged.children.filter((child) => child instanceof Mesh);
  expect(meshes).toHaveLength(6);
  const [table, leaf, tangentLeaf, panel, frost, glass] = meshes;
  expect(table.material).toBeInstanceOf(MergedMaterial);
  for (const alphaTested of [leaf, tangentLeaf]) expect(alphaTested.material.alphaTestNode).not.toBeNull();
  for (const tangents of [tangentLeaf, panel]) expect(tangents.geometry.getAttribute("tangent")).toBeDefined();
  expect(frost.material.transparent).toBe(true);
  expect(glass.material.type).toBe("MeshPhysicalMaterial");
  expect(glass.material.transparent).toBe(true);
  // Two boxes of 12 triangles, a box of vertex colours, three instanced spheres of 168 triangles, the slab, the ground,
  // four faces of the two-material box; the hidden box goes. The double-sided leaves are added both ways; the panel's
  // sphere has 960.
  expect(triangles(table.geometry)).toBe(12 + 12 + 12 + 3 * 168 + 12 + 2 + 8);
  expect([leaf, tangentLeaf].map(({ geometry }) => triangles(geometry))).toEqual([4, 4]);
  expect(triangles(panel.geometry)).toBe(960);
  expect([frost, glass].map(({ geometry }) => triangles(geometry))).toEqual([12, 12]);
  // The back faces of the normal-mapped leaf without tangents read their normal map with a row of their own.
  expect(merged.materials.map(({ name }) => name).sort()).toEqual(["brick", "frost", "ground", "leaf", "leaf", "metal", "panel", "slab", "tiles", "tinted"]);
  expect(merged.materials.find(({ name }) => name === "tiles")?.userData).toEqual({ weather: 0.5 });
  expect([table.castShadow, table.receiveShadow]).toEqual([true, true]);
  expect([glass.castShadow, glass.receiveShadow]).toEqual([false, false]);
  for (const name of ["position", "normal", "uv", "color", "materialId"])
    expect(table.geometry.getAttribute(name).count).toBe(table.geometry.getAttribute("position").count);
  merged.dispose();
});

test("stores a merged mesh once per block format and reads back the draws it built", async () => {
  const before = (await saved().catch(() => [])).length;
  const built = await new CachedMergedMeshLoader().loadAsync({ source: inline(() => scene(), "stored") });
  const entries = await saved();
  expect(entries).toHaveLength(before + 2);
  // Under the same identity, the cache key; reading it must not run the source.
  const unrun = () => {
    throw new Error("the stored mesh was built again");
  };
  const read = await new CachedMergedMeshLoader().loadAsync({ source: inline(unrun, "stored") });
  expect(await saved()).toEqual(entries);
  const shape = (merged: typeof built) => ({
    materials: merged.materials,
    meshes: merged.children.map((child) => (child instanceof Mesh ? [child.material.type, triangles(child.geometry), child.castShadow] : [])),
  });
  expect(shape(read)).toEqual(shape(built));
});

test("refuses what it cannot merge, naming it", async () => {
  const load = (make: () => Group, id: string) => new CachedMergedMeshLoader().loadAsync({ source: inline(make, id) });
  const nodes = new MeshStandardNodeMaterial({ name: "grime" });
  nodes.colorNode = color("#ff0000");
  await expect(load(() => new Group().add(new Mesh(new BoxGeometry(), nodes)), "nodes")).rejects.toThrow(/material "grime" sets colorNode/);
  const basic = new MeshBasicMaterial({ name: "decal", map: checker(4, 1, [0, 0, 0, 255], [255, 255, 255, 255], true) });
  await expect(load(() => new Group().add(new Mesh(new BoxGeometry(), basic)), "basic")).rejects.toThrow(
    /"decal" .* has map; only table materials keep textures/,
  );
  await expect(load(() => new Group().add(new SkinnedMesh(new BoxGeometry(), basic)), "skinned")).rejects.toThrow(/skinned or morphed/);
  await expect(load(() => new Group().add(new BatchedMesh(1, 24, 36, basic)), "batched")).rejects.toThrow(/BatchedMesh/);
  await expect(load(() => new Group().add(new Line(new BoxGeometry(), basic)), "line")).rejects.toThrow(/is a Line; only meshes merge/);
  await expect(load(() => new Group().add(new LOD().addLevel(new Mesh(new BoxGeometry(), basic))), "lod")).rejects.toThrow(/is a LOD/);
  const tagged = new MeshStandardMaterial({ name: "tagged", userData: { at: new Vector3() } });
  await expect(load(() => new Group().add(new Mesh(new BoxGeometry(), tagged)), "userData")).rejects.toThrow(/"tagged" has userData that is not plain JSON/);
});

test("merges a mesh of one material whole, whatever its geometry's groups, as three draws it", async () => {
  const grouped = new BoxGeometry();
  grouped.clearGroups();
  grouped.addGroup(0, 6, 0);
  const merged = await new CachedMergedMeshLoader().loadAsync({
    source: inline(() => new Group().add(new Mesh(grouped, new MeshStandardMaterial())), "grouped"),
  });
  expect(merged.children.map((child) => (child instanceof Mesh ? triangles(child.geometry) : 0))).toEqual([12]);
});
