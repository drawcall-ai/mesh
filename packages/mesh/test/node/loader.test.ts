import { mkdtemp, readdir, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { CachedMergedMeshLoader, MergedMaterial } from "@drawcall/mesh";
import { Mesh, MeshStandardNodeMaterial, SkinnedMesh, BoxGeometry, Group, MeshBasicMaterial, type BufferGeometry } from "three/webgpu";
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

test("merges the table's materials into one draw and keeps a transparent physical material in another", async () => {
  const merged = await new CachedMergedMeshLoader().loadAsync({ source: inline(() => scene(), "scene") });
  const meshes = merged.children.filter((child) => child instanceof Mesh);
  expect(meshes).toHaveLength(2);
  const [table, glass] = meshes;
  expect(table.material).toBeInstanceOf(MergedMaterial);
  expect(glass.material.type).toBe("MeshPhysicalMaterial");
  expect(glass.material.transparent).toBe(true);
  // Two boxes of 12 triangles, a double-sided plane added both ways, a box of vertex colours, three instanced spheres of
  // 168 triangles; the hidden box goes.
  expect(triangles(table.geometry)).toBe(12 + 12 + 2 * 2 + 12 + 3 * 168);
  expect(triangles(glass.geometry)).toBe(12);
  expect(merged.materials.map(({ name }) => name).sort()).toEqual(["brick", "leaf", "metal", "tiles", "tinted"]);
  expect(merged.materials.find(({ name }) => name === "tiles")?.userData).toEqual({ weather: 0.5 });
  // Geometry is in world space: the instances stand at their own places.
  table.geometry.computeBoundingBox();
  expect(table.geometry.boundingBox?.max.z).toBeCloseTo(1.15, 2);
  // One box casts and nothing receives, so the table's draw casts, collapsing the rest in shadow passes, and receives none.
  expect([table.castShadow, table.receiveShadow]).toEqual([true, false]);
  for (const name of ["position", "normal", "uv", "color", "materialId"])
    expect(table.geometry.getAttribute(name).count).toBe(table.geometry.getAttribute("position").count);
  merged.dispose();
});

test("stores a merged scene once per block format and reads it back", async () => {
  await new CachedMergedMeshLoader().loadAsync({ source: inline(() => scene(), "scene") });
  const entries = await saved();
  expect(entries).toHaveLength(2);
  const merged = await new CachedMergedMeshLoader().loadAsync({ source: inline(() => scene(), "scene") });
  expect(await saved()).toEqual(entries);
  expect(merged.children).toHaveLength(2);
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
});
