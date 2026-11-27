import { mkdtemp, readdir, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { CachedMeshLoader, MergedMaterial, type MergedMesh } from "@drawcall/mesh";
import { BoxGeometry, DataTexture, Group, Mesh, MeshStandardMaterial, PlaneGeometry, SRGBColorSpace, type BufferGeometry } from "three/webgpu";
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
const shape = (merged: MergedMesh) => ({
  materials: merged.materials,
  meshes: merged.children.map((child) => (child instanceof Mesh ? [child.material.type, triangles(child.geometry), child.geometry.hasAttribute("ao")] : [])),
});

test("stores a merged mesh's geometry once and its textures once per block format, and reads back the draws it built", async () => {
  const before = (await saved()).length;
  const built = await new CachedMeshLoader().loadAsync({ source: inline(() => scene(), "stored") });
  const entries = await saved();
  expect(entries).toHaveLength(before + 3);
  expect(built.children).toHaveLength(1);
  // Under the same identity, the cache key; reading it must not run the source.
  const unrun = () => {
    throw new Error("the stored mesh was built again");
  };
  const read = await new CachedMeshLoader().loadAsync({ source: inline(unrun, "stored") });
  expect(await saved()).toEqual(entries);
  expect(shape(read)).toEqual(shape(built));
});

test("bakes AO into the merged mesh, refined where it varies, storing its geometry apart and sharing its textures", async () => {
  const plain = await new CachedMeshLoader().loadAsync({ source: inline(() => scene(), "ao") });
  const before = (await saved()).length;
  const baked = await new CachedMeshLoader().loadAsync({ source: inline(() => scene(), "ao"), ao: true });
  expect(await saved()).toHaveLength(before + 1);
  // The same bake under its options spelled out.
  await new CachedMeshLoader().loadAsync({ source: inline(() => scene(), "ao"), ao: { radius: 1 } });
  expect(await saved()).toHaveLength(before + 1);
  const [mesh] = baked.children;
  if (!(mesh instanceof Mesh && mesh.material instanceof MergedMaterial)) throw new Error("the merged mesh draws no table");
  const attribute = mesh.geometry.getAttribute("ao");
  expect(attribute.count).toBe(mesh.geometry.getAttribute("position").count);
  const ao = Array.from({ length: attribute.count }, (_, i) => attribute.getX(i));
  expect(Math.min(...ao)).toBeLessThan(0.7);
  expect(Math.max(...ao)).toBeGreaterThan(0.95);
  const [unbaked] = plain.children;
  if (!(unbaked instanceof Mesh)) throw new Error("the merged mesh draws nothing");
  // Refined around the box, but simplified where AO runs straight: about a thousand triangles, not the tens of thousands
  // of a grid fine enough for its contact shadow.
  expect(triangles(mesh.geometry)).toBeGreaterThan(triangles(unbaked.geometry));
  expect(triangles(mesh.geometry)).toBeLessThan(2000);
  expect(baked.materials).toEqual(plain.materials);
  await expect(new CachedMeshLoader().loadAsync({ source: inline(() => scene(), "radius"), ao: { radius: 0 } })).rejects.toThrow(/AO radius/);
});
