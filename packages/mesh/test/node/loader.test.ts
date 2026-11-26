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

test("merges the table's materials into a draw per pipeline state and keeps a transparent physical material", async () => {
  const merged = await new CachedMergedMeshLoader().loadAsync({ source: inline(() => scene(), "scene") });
  const meshes = merged.children.filter((child) => child instanceof Mesh);
  expect(meshes).toHaveLength(3);
  const [table, leaf, glass] = meshes;
  expect(table.material).toBeInstanceOf(MergedMaterial);
  expect(leaf.material.alphaTestNode).not.toBeNull();
  expect(glass.material.type).toBe("MeshPhysicalMaterial");
  expect(glass.material.transparent).toBe(true);
  // Two boxes of 12 triangles, a box of vertex colours, three instanced spheres of 168 triangles, the panel's sphere of 960, the slab,
  // the ground; the hidden box goes. The double-sided leaf is added both ways.
  expect(triangles(table.geometry)).toBe(12 + 12 + 12 + 3 * 168 + 960 + 12 + 2);
  expect(triangles(leaf.geometry)).toBe(2 * 2);
  expect(triangles(glass.geometry)).toBe(12);
  expect(merged.materials.map(({ name }) => name).sort()).toEqual(["brick", "ground", "leaf", "leaf", "metal", "panel", "slab", "tiles", "tinted"]);
  expect(merged.materials.find(({ name }) => name === "tiles")?.userData).toEqual({ weather: 0.5 });
  // The normal-mapped leaf's back faces read their normal map with an entry of their own.
  // Geometry is in world space: its top is the top of the tinted box, raised to 1.3.
  table.geometry.computeBoundingBox();
  expect(table.geometry.boundingBox?.max.y).toBeCloseTo(1.5, 5);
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
  const read = await new CachedMergedMeshLoader().loadAsync({ source: inline(() => scene(), "stored") });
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
    /"decal" .* has map; only standard materials keep textures/,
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
