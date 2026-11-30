import { mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { gunzipSync } from "node:zlib";
import { createCanvas } from "@drawcall/webgpu";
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
  Vector2,
  Vector3,
} from "three/webgpu";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { afterAll, beforeAll, expect, test } from "vitest";
// The reader the loader reads stored rows with, which keeps no public trace of them.
import { readMerged } from "../src/merged/read.ts";
import type { MergedGltf } from "../src/merged/schema.ts";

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

/** The name and bytes of every stored entry, without the cache's header. */
async function stored(): Promise<[string, Uint8Array][]> {
  const cache = join(directory, "public/_cache");
  return Promise.all(
    (await readdir(cache)).map(async (name): Promise<[string, Uint8Array]> => {
      const file = new Uint8Array(await readFile(join(cache, name)));
      return [name, file.subarray(4 + new DataView(file.buffer).getUint32(0, true))];
    }),
  );
}

/** Whether `bytes` are gzip-compressed, as the stored binary file is. */
const isGzip = (bytes: Uint8Array) => bytes[0] === 0x1f && bytes[1] === 0x8b;

/** The files a glTF names: its binary file `bin`, and a small WebP for each image, which stands in for its own. */
async function filesOf(bin: Uint8Array): Promise<(uri: string) => Uint8Array> {
  const image = new Uint8Array(
    await sharp({ create: { width: 4, height: 4, channels: 4, background: "#808080" } })
      .webp()
      .toBuffer(),
  );
  return (uri) => (uri.endsWith(".webp") ? image : bin);
}

/** Errors the Khronos validator finds in glTF `file`, which may not know a custom extension. */
async function errors(file: Uint8Array, files: (uri: string) => Uint8Array): Promise<string[]> {
  const report = await validateBytes(file, { maxIssues: 0, externalResourceFunction: async (uri) => files(uri) });
  return report.issues.messages.filter((issue) => issue.severity === 0).map((issue) => `${issue.code} ${issue.pointer ?? ""}: ${issue.message}`);
}

/** glTF `file` as three's GLTFLoader opens it, the files it names `files`. */
async function opened(file: Uint8Array, files: (uri: string) => Uint8Array) {
  // Browser globals, which decode images, as @drawcall/webgpu's canvas installs them.
  const canvas = await createCanvas(1, 1);
  const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
  loader.manager.setURLModifier((url) => (url.startsWith("http://localhost/") ? URL.createObjectURL(new Blob([files(url.slice(17)).slice()])) : url));
  try {
    return await loader.parseAsync(file.slice().buffer, "http://localhost/");
  } finally {
    await canvas.dispose();
  }
}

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
 * A textured box, rougher than glTF's range, and tiles of a turned texture on a ground, a transmissive glass kept as
 * it is, a lamp and a probe.
 */
function scene(): Group {
  const map = new DataTexture(new Uint8Array([200, 80, 60, 255, 120, 40, 30, 255, 120, 40, 30, 255, 200, 80, 60, 255]), 2, 2);
  map.colorSpace = SRGBColorSpace;
  map.repeat.set(-2, 2);
  map.needsUpdate = true;
  const ground = new Mesh(new PlaneGeometry(4, 4).rotateX(-Math.PI / 2), new MeshStandardMaterial({ name: "ground", roughness: 0.7 }));
  const box = new Mesh(
    new BoxGeometry(0.5, 0.5, 0.5).translate(0, 0.25, 0),
    new MeshStandardMaterial({ name: "brick", map, roughness: 1.5, emissive: new Color(0.3, 0.7, 0.9), emissiveIntensity: 3 }),
  );
  const glass = new Mesh(new PlaneGeometry(1, 1).translate(1, 0.5, 0), new MeshPhysicalMaterial({ name: "glass", transmission: 1, transparent: true }));
  const normalMap = new DataTexture(new Uint8Array([128, 128, 255, 255]), 1, 1);
  normalMap.needsUpdate = true;
  // An unrotated matrix set by hand, whose +0 three's formula reads back as -0.
  normalMap.matrixAutoUpdate = false;
  normalMap.matrix.set(2, 0, 0, 0, 3, 0, 0, 0, 1);
  const tiles = new Mesh(
    new BoxGeometry(0.5, 0.1, 0.5).translate(-1, 0.05, 0),
    new MeshStandardMaterial({ name: "tiles", map: turned(), normalMap, normalScale: new Vector2(1, -1) }),
  );
  tiles.castShadow = true;
  const lamp = new PointLight("white", 2, 0, 2);
  lamp.position.set(1, 1.5, 0);
  return new Group().add(ground, box, glass, tiles, lamp, new ReflectionProbe(new Box3(new Vector3(-2, 0, -2), new Vector3(2, 2, 2))));
}

test("stores a merged mesh as a valid glTF that three's GLTFLoader opens with its materials", async () => {
  const merged = await new CachedMeshLoader().loadAsync({ source: inline(scene, "gltf"), bake: { ao: true, resolution: 16 } });
  const entries = (await stored()).map(([, bytes]) => bytes);
  // The JSON, and the binary file, gzip-compressed, beside the textures' WebP files.
  const [json] = entries.filter((bytes) => bytes[0] === "{".charCodeAt(0));
  const [gzipped] = entries.filter(isGzip);
  const files = await filesOf(new Uint8Array(gunzipSync(gzipped)));
  expect(await errors(json, files)).toEqual([]);
  // The rows read back exactly as built: a roughness beyond glTF's range, emission brighter than 1, an unequal normal
  // scale, shadow flags, and the turned texture's transform.
  const decodeFile = async (file: Uint8Array) => new Uint8Array(await sharp(file).ensureAlpha().raw().toBuffer());
  const read = await readMerged(json, decodeFile, Promise.resolve(gzipped), async () => undefined).merged;
  const rows = read?.materials;
  expect(read?.batches.some(({ material }) => "kept" in material && material.kept.type === "MeshPhysicalMaterial")).toBe(true);
  expect(rows?.find((row) => row.name === "brick")).toMatchObject({
    roughness: 1.5,
    emissive: [0.3 * 3, 0.7 * 3, 0.9 * 3],
    maps: { map: { transform: transformOf(Object.assign(new Texture(), { repeat: new Vector2(-2, 2) })) } },
  });
  expect(rows?.find((row) => row.name === "tiles")).toMatchObject({
    castShadow: true,
    normalScale: [1, -1],
    maps: { map: { transform: transformOf(turned()) }, normalMap: { transform: [2, 0, 0, 0, 3, 0] } },
  });
  // Without its binary file, the geometry and the single-colour textures it holds do not read, and the mesh merges again.
  const webpFile = entries.find((bytes) => new TextDecoder().decode(bytes.subarray(0, 4)) === "RIFF");
  const missing = readMerged(json, decodeFile, Promise.resolve(undefined), async () => webpFile);
  expect(await missing.merged).toBeUndefined();
  const document: MergedGltf = JSON.parse(new TextDecoder().decode(json));
  const embedded = (document.textures ?? []).map(({ extensions }) => document.images?.[extensions.EXT_texture_webp.source].bufferView !== undefined);
  expect(embedded.filter(Boolean)).toHaveLength(1);
  expect((await Promise.all(missing.images)).map((image) => image === undefined)).toEqual(embedded);
  const gltf = await opened(json, files);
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

test("fails once, without an unhandled rejection, where a stored binary file is damaged", async () => {
  const cache = join(directory, "public/_cache");
  // The gzip-compressed binary file, which holds the single-colour textures too, cut in half.
  const entry = (await stored()).find(([, bytes]) => isGzip(bytes));
  if (!entry) throw new Error("no binary file was stored");
  const [binary, bytes] = entry;
  const file = await readFile(join(cache, binary));
  await writeFile(join(cache, binary), file.subarray(0, file.length - bytes.length / 2));
  const unrun = inline(() => {
    throw new Error("the stored mesh was built again");
  }, "gltf");
  const load = () => new CachedMeshLoader().loadAsync({ source: unrun, bake: { ao: true, resolution: 16 } });
  await expect(load()).rejects.not.toThrow(/built again/);
  // Cut inside the cache's own header, which fails its load while the JSON's is under way.
  await writeFile(join(cache, binary), new Uint8Array(2));
  await expect(load()).rejects.toThrow(/truncated/);
});
