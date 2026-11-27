import { mkdtemp, readFile, readdir, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { CachedMeshLoader, MergedMaterial, type MergedMesh } from "@drawcall/mesh";
import sharp from "sharp";
import {
  BoxGeometry,
  DataTexture,
  Group,
  ImageBitmapLoader,
  Mesh,
  MeshStandardMaterial,
  PlaneGeometry,
  SRGBColorSpace,
  Texture,
  type BufferGeometry,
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
  meshes: merged.children.map((child) =>
    child instanceof Mesh ? [child.material.type, triangles(child.geometry), child.geometry.hasAttribute("bakedUv")] : [],
  ),
  occluded: merged.occlusion !== null,
});

test("stores a merged mesh's geometry, and each texture as image files, and reads back the draws it built", async () => {
  const before = (await saved()).length;
  const built = await new CachedMeshLoader().loadAsync({ source: inline(() => scene(), "stored") });
  const entries = await saved();
  // The geometry and the brick's map; the plain ground and the textured brick draw apart.
  expect(entries).toHaveLength(before + 2);
  expect(built.children).toHaveLength(2);
  // Under the same identity, the cache key; reading it must not run the source.
  const unrun = () => {
    throw new Error("the stored mesh was built again");
  };
  const read = await new CachedMeshLoader().loadAsync({ source: inline(unrun, "stored") });
  expect(await saved()).toEqual(entries);
  expect(shape(read)).toEqual(shape(built));
});

test("bakes AO into a map over the merged mesh, stored apart from the mesh without it, and reads it back", async () => {
  const plain = await new CachedMeshLoader().loadAsync({ source: inline(() => scene(), "ao") });
  const before = (await saved()).length;
  const baked = await new CachedMeshLoader().loadAsync({ source: inline(() => scene(), "ao"), ao: true });
  const entries = await saved();
  // The geometry, the brick's map and the AO map.
  expect(entries).toHaveLength(before + 3);
  // The same bake under its options spelled out reads what it stored, without running the source.
  const unrun = () => {
    throw new Error("the stored mesh was built again");
  };
  const read = await new CachedMeshLoader().loadAsync({ source: inline(unrun, "ao"), ao: { radius: 1, density: 50 } });
  expect(await saved()).toEqual(entries);
  expect(shape(read)).toEqual(shape(baked));
  const total = (merged: MergedMesh) => merged.children.reduce((sum, child) => sum + (child instanceof Mesh ? triangles(child.geometry) : 0), 0);
  for (const mesh of baked.children) {
    if (!(mesh instanceof Mesh && mesh.material instanceof MergedMaterial)) throw new Error("the merged mesh draws no table");
    expect(mesh.geometry.getAttribute("bakedUv").count).toBe(mesh.geometry.getAttribute("position").count);
  }
  expect(baked.occlusion).not.toBeNull();
  expect(plain.occlusion).toBeNull();
  // The map carries AO, so the triangles stay the merge's but for the 4 m ground's two, which the box darkens and which
  // are longer than four radii: each is halved once, into four.
  expect(total(baked)).toBe(total(plain) + 6);
  expect(baked.materials).toEqual(plain.materials);
  await expect(new CachedMeshLoader().loadAsync({ source: inline(() => scene(), "radius"), ao: { radius: 0 } })).rejects.toThrow(/AO radius/);
});

test("stores byte-identical entries for the same source", async () => {
  const cache = join(directory, "public/_cache");
  const entries = async () => {
    await rm(cache, { recursive: true, force: true });
    await new CachedMeshLoader().loadAsync({ source: inline(() => scene(), "same"), ao: true });
    return Promise.all((await readdir(cache)).sort().map((name) => readFile(join(cache, name))));
  };
  const first = await entries();
  expect(first).toHaveLength(3);
  expect(await entries()).toEqual(first);
});

test("stores a texture that is an image file the source loaded as that file", async () => {
  // A 16x16 PNG of noise, which a lossy encoding would change.
  const texels = Uint8Array.from({ length: 16 * 16 * 3 }, (_, i) => (i * 97) % 251);
  const png = await sharp(texels, { raw: { width: 16, height: 16, channels: 3 } })
    .png()
    .toBuffer();
  const url = `data:image/png;base64,${png.toString("base64")}`;
  const filed = async () => {
    const image = await new ImageBitmapLoader().setOptions({ imageOrientation: "flipY" }).loadAsync(url);
    const map = new Texture(image);
    map.colorSpace = SRGBColorSpace;
    map.flipY = false;
    map.needsUpdate = true;
    return new Group().add(new Mesh(new BoxGeometry(), new MeshStandardMaterial({ name: "noise", map })));
  };
  const before = new Set((await saved()).map(([name]) => name));
  const built = await new CachedMeshLoader().loadAsync({ source: inline(filed, "filed") });
  const cache = join(directory, "public/_cache");
  const added = (await saved()).filter(([name]) => !before.has(String(name)));
  const stored = await Promise.all(added.map(([name]) => readFile(join(cache, String(name)))));
  expect(stored.some((entry) => entry.includes(png))).toBe(true);
  // And reads it back, decoding the file upside down, as three read it.
  const read = await new CachedMeshLoader().loadAsync({ source: inline(filed, "filed") });
  expect(shape(read)).toEqual(shape(built));
});
