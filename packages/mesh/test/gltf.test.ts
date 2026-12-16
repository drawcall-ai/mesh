import { globSync } from "node:fs";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
// Browser globals, which decode images, as importing @drawcall/webgpu installs them.
import "@drawcall/webgpu";
import { CachedMeshLoader, ReflectionProbe } from "@drawcall/mesh";
import { validateBytes } from "gltf-validator";
import { MeshoptDecoder } from "meshoptimizer/decoder";
import sharp from "sharp";
import {
  Box3,
  Color,
  BoxGeometry,
  DataTexture,
  Group,
  Mesh,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  PlaneGeometry,
  PointLight,
  SRGBColorSpace,
  Texture,
  Vector3,
} from "three/webgpu";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { afterAll, beforeAll, expect, test } from "vitest";
// The reader the loader reads stored rows and texture data with, which keeps no public trace of them.
import { readMerged } from "../src/merged/read.ts";

const cwd = process.cwd();
let directory = "";
beforeAll(async () => {
  directory = await mkdtemp(join(tmpdir(), "mesh-gltf-"));
  process.chdir(directory);
});
afterAll(async () => {
  process.chdir(cwd);
  await rm(directory, { recursive: true, force: true });
});

/** The cache plugin tags each function a load passes inline with its identity; tests stand in for it. */
const inline = <T extends object>(fn: T, id: string): T => Object.assign(fn, { [Symbol.for("@drawcall/cache.function")]: id });

/** The path of the one file stored, below the cache, and its bytes. */
async function stored(): Promise<[string, Uint8Array]> {
  const [name, ...others] = globSync("entries/*/*", { cwd: join(directory, "public/_cache") });
  if (!name || others.length > 0) throw new Error(`expected one stored file, found ${others.length + (name ? 1 : 0)}`);
  return [name, new Uint8Array(await readFile(join(directory, "public/_cache", name)))];
}

/** Errors the Khronos validator finds in GLB `file`, which may not know an extension. */
async function errors(file: Uint8Array): Promise<string[]> {
  const report = await validateBytes(file, { maxIssues: 0 });
  return report.issues.messages.filter((issue) => issue.severity === 0).map((issue) => `${issue.code} ${issue.pointer ?? ""}: ${issue.message}`);
}

/** GLB `file` as three's GLTFLoader opens it. */
const opened = (file: Uint8Array) => new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).parseAsync(file.slice().buffer, "");

/** `texture`'s uv transform as three draws it, `Matrix3.elements` 0, 3, 6 and 1, 4, 7. */
function transformOf(texture: Texture): number[] {
  texture.updateMatrix();
  const e = texture.matrix.elements;
  return [e[0], e[3], e[6], e[1], e[4], e[7]];
}

/** A texture rotated with unequal and mirrored repeats, which KHR_texture_transform's order applies differently from three's. */
function turned(): DataTexture {
  const texture = new DataTexture(new Uint8Array([90, 90, 200, 255, 30, 30, 120, 255, 30, 30, 120, 255, 90, 90, 200, 255]), 2, 2);
  texture.repeat.set(-1, 2);
  texture.rotation = 0.5;
  texture.needsUpdate = true;
  return texture;
}

/**
 * A box of an anisotropic colour texture, rougher than glTF's range, and tiles of a turned texture on a ground, a
 * transmissive glass kept as it is, a lamp and a probe.
 */
function scene(): Group {
  const map = new DataTexture(new Uint8Array([200, 80, 60, 255, 120, 40, 30, 255, 120, 40, 30, 255, 200, 80, 60, 255]), 2, 2);
  map.colorSpace = SRGBColorSpace;
  map.repeat.set(-2, 2);
  map.anisotropy = 4;
  map.needsUpdate = true;
  const ground = new Mesh(new PlaneGeometry(4, 4).rotateX(-Math.PI / 2), new MeshStandardMaterial({ name: "ground", roughness: 0.7 }));
  const box = new Mesh(
    new BoxGeometry(0.5, 0.5, 0.5).translate(0, 0.25, 0),
    new MeshStandardMaterial({ name: "brick", map, roughness: 1.5, emissive: new Color(0.3, 0.7, 0.9), emissiveIntensity: 3 }),
  );
  const glass = new Mesh(new PlaneGeometry(1, 1).translate(1, 0.5, 0), new MeshPhysicalMaterial({ name: "glass", transmission: 1, transparent: true }));
  const normalMap = new DataTexture(new Uint8Array([128, 128, 255, 255]), 1, 1);
  normalMap.needsUpdate = true;
  const tiles = new Mesh(new BoxGeometry(0.5, 0.1, 0.5).translate(-1, 0.05, 0), new MeshStandardMaterial({ name: "tiles", map: turned(), normalMap }));
  const lamp = new PointLight("white", 2, 0, 2);
  lamp.position.set(1, 1.5, 0);
  return new Group().add(ground, box, glass, tiles, lamp, new ReflectionProbe(new Box3(new Vector3(-2, 0, -2), new Vector3(2, 2, 2))));
}

test("stores a merged mesh as a valid glTF that three's GLTFLoader opens with its materials", async () => {
  const merged = await new CachedMeshLoader().loadAsync({ source: inline(scene, "gltf"), bake: { ao: true, resolution: 16 } });
  const [, glb] = await stored();
  expect(await errors(glb)).toEqual([]);
  // The reader takes rows and texture data from DRAWCALL_merged rather than from the glTF materials and samplers viewers
  // draw: the box's roughness beyond glTF's range, and its colour texture's anisotropy, which glTF samplers lack.
  const decodeFile = async (file: Uint8Array) => new Uint8Array(await sharp(file).ensureAlpha().raw().toBuffer());
  const read = readMerged(glb, decodeFile);
  const mesh = await read.merged;
  expect(mesh.batches.some(({ material }) => "kept" in material && material.kept.type === "MeshPhysicalMaterial")).toBe(true);
  expect(mesh.materials.find((row) => row.name === "brick")?.roughness).toBe(1.5);
  expect(read.textures.some((texture) => texture.header.sampler.anisotropy === 4)).toBe(true);
  const gltf = await opened(glb);
  // Each draw where the merged mesh places it.
  const [box, built] = [new Box3().setFromObject(gltf.scene), new Box3().setFromObject(merged)];
  expect([...box.min.toArray(), ...box.max.toArray()].every((v, i) => Math.abs(v - [...built.min.toArray(), ...built.max.toArray()][i]) < 1e-3)).toBe(true);
  const meshes: Mesh[] = [];
  gltf.scene.traverse((object) => object instanceof Mesh && meshes.push(object));
  // Every table material as a standard material, and the kept glass, which has none, with GLTFLoader's default.
  const named = Object.fromEntries(meshes.flatMap(({ material }) => (material instanceof MeshStandardMaterial ? [[material.name, material]] : [])));
  expect(Object.keys(named).sort()).toEqual(["", "brick", "ground", "tiles"]);
  expect(named.ground.roughness).toBeCloseTo(0.7);
  // three's GLTFLoader puts the turned texture's offset, rotation and repeats back as three built them.
  expect(named.tiles.map && transformOf(named.tiles.map).every((v, i) => Math.abs(v - transformOf(turned())[i]) < 1e-9)).toBe(true);
  expect(named.brick.roughness).toBe(1);
  expect(named.brick.emissiveIntensity).toBeCloseTo(2.7);
});

test("fails once, without an unhandled rejection, where the stored file is damaged, and merges again where it is missing", async () => {
  const cache = join(directory, "public/_cache");
  // The stored file cut in half.
  const [name, glb] = await stored();
  await writeFile(join(cache, name), glb.subarray(0, glb.length / 2));
  const unrun = inline(() => {
    throw new Error("the stored mesh was built again");
  }, "gltf");
  const load = () => new CachedMeshLoader().loadAsync({ source: unrun, bake: { ao: true, resolution: 16 } });
  await expect(load()).rejects.not.toThrow(/built again/);
  await rm(join(cache, name));
  await expect(load()).rejects.toThrow(/built again/);
});
