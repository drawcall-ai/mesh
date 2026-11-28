import { deviceOf } from "@drawcall/bindless";
import { MergedMaterial, MergedMesh, blockFormatOf, type Baked, type ReflectionCapture } from "@drawcall/merge";
import { build } from "@drawcall/merge/build";
import { color, float } from "three/tsl";
import {
  BatchedMesh,
  BoxGeometry,
  DoubleSide,
  Group,
  LOD,
  Line,
  Mesh,
  MeshBasicMaterial,
  PerspectiveCamera,
  RenderTarget,
  Scene,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  MeshStandardNodeMaterial,
  SkinnedMesh,
  SphereGeometry,
  Vector3,
  WebGPURenderer,
  type BufferGeometry,
  type Object3D,
} from "three/webgpu";
import { afterAll, expect, test } from "vitest";
import { checker, scene } from "./scene.ts";

const renderer = new WebGPURenderer();
await renderer.init();
afterAll(() => renderer.dispose());

const format = blockFormatOf(deviceOf(renderer).features);
/**
 * `object` merged, its textures blocks of zeros: these tests look at what merging makes, and the loader's tests at how
 * textures are compressed and drawn. With `baked`, as though baked so, every vertex of a table batch taking `values`.
 */
const merge = async (object: Object3D, baked: Baked | null = null, values: number[] = []) => {
  const built = await build(object, renderer);
  for (const batch of built.batches)
    if (values.length && batch.materialId)
      batch.baked = Float32Array.from({ length: batch.materialId.length * values.length }, (_, i) => values[i % values.length]);
  const textures = built.images.map(({ pixels, levels, opaque, ...image }) => {
    // A 4x4 block takes 16 bytes, but 8 in BC4, for one channel.
    const bytes = format === "bc7" && image.channels === 1 ? 8 : 16;
    const size = (side: number, level: number) => Math.ceil(Math.max(1, side >> level) / 4);
    return { ...image, levels: Array.from({ length: levels }, (_, level) => new Uint8Array(size(image.width, level) * size(image.height, level) * bytes)) };
  });
  return new MergedMesh({ ...built, baked: baked ?? built.baked, format, textures });
};
const triangles = (geometry: BufferGeometry) => (geometry.index?.count ?? 0) / 3;

test("merges the table's materials into a draw per pipeline state, side, textures and tangents, and keeps a transparent coated physical material", async () => {
  const merged = await merge(scene());
  const meshes = merged.children.filter((child) => child instanceof Mesh);
  expect(meshes).toHaveLength(8);
  // By the slots their materials have textures in: base colour and roughness, base colour and normals, base colour.
  const [brick, tiles, leaf, tangentLeaf, table, panel, frost, glass] = meshes;
  for (const opaque of [brick, tiles, table]) expect(opaque.material).toBeInstanceOf(MergedMaterial);
  for (const alphaTested of [leaf, tangentLeaf]) expect(alphaTested.material.alphaTestNode).not.toBeNull();
  for (const tangents of [tangentLeaf, panel]) expect(tangents.geometry.getAttribute("tangent")).toBeDefined();
  expect(frost.material.transparent).toBe(true);
  expect(glass.material.type).toBe("MeshPhysicalMaterial");
  expect(glass.material.transparent).toBe(true);
  // Each box of 12 triangles and what the two-material box draws of it; a box of vertex colours, three instanced spheres
  // of 168 triangles, the slab and the ground; the hidden box goes. The double-sided leaves draw apart, both sides of each
  // of their triangles; the panel's sphere has 960.
  expect([brick, tiles, table].map(({ geometry }) => triangles(geometry))).toEqual([12 + 6, 12 + 4, 12 + 3 * 168 + 12 + 2]);
  expect([leaf, tangentLeaf].map(({ geometry }) => triangles(geometry))).toEqual([2, 2]);
  for (const alphaTested of [leaf, tangentLeaf]) expect(alphaTested.material.side).toBe(DoubleSide);
  expect(triangles(panel.geometry)).toBe(960);
  expect([frost, glass].map(({ geometry }) => triangles(geometry))).toEqual([12, 12]);
  expect(merged.materials.map(({ name }) => name).sort()).toEqual(["brick", "frost", "ground", "leaf", "metal", "panel", "slab", "tiles", "tinted"]);
  expect(merged.materials.find(({ name }) => name === "tiles")?.userData).toEqual({ weather: 0.5 });
  expect([table.castShadow, table.receiveShadow]).toEqual([true, true]);
  expect([glass.castShadow, glass.receiveShadow]).toEqual([false, false]);
  // The opaque table draws of more than a few triangles draw their depth first; the alpha-tested leaves do not.
  const depths = meshes.map((mesh) => mesh.children.filter((child) => child instanceof Mesh).length);
  expect(depths).toEqual([0, 0, 0, 0, 1, 1, 0, 0]);
  // Nodes added to a merged material later reach its depth too, which compiles again with it.
  const [tableDepth] = table.children;
  if (!(tableDepth instanceof Mesh)) throw new Error("the table draws no depth first");
  const version = tableDepth.material.version;
  table.material.alphaTestNode = float(0.5);
  table.material.needsUpdate = true;
  expect(tableDepth.material.alphaTestNode).toBe(table.material.alphaTestNode);
  expect(tableDepth.material.version).toBe(version + 1);
  for (const name of ["position", "normal", "uv", "color", "materialId"])
    expect(table.geometry.getAttribute(name).count).toBe(table.geometry.getAttribute("position").count);
  merged.dispose();
});

test("refuses what it cannot merge, naming it", async () => {
  const nodes = new MeshStandardNodeMaterial({ name: "grime" });
  nodes.colorNode = color("#ff0000");
  await expect(merge(new Group().add(new Mesh(new BoxGeometry(), nodes)))).rejects.toThrow(/material "grime" sets colorNode/);
  const basic = new MeshBasicMaterial({ name: "decal", map: checker(4, 1, [0, 0, 0, 255], [255, 255, 255, 255], true) });
  await expect(merge(new Group().add(new Mesh(new BoxGeometry(), basic)))).rejects.toThrow(/"decal" .* has map; only table materials keep textures/);
  const lacquer = new MeshPhysicalMaterial({ name: "lacquer", clearcoat: 1, map: checker(4, 1, [0, 0, 0, 255], [255, 255, 255, 255], true) });
  await expect(merge(new Group().add(new Mesh(new BoxGeometry(), lacquer)))).rejects.toThrow(/"lacquer" .* has map; only table materials keep textures/);
  await expect(merge(new Group().add(new SkinnedMesh(new BoxGeometry(), basic)))).rejects.toThrow(/skinned or morphed/);
  await expect(merge(new Group().add(new BatchedMesh(1, 24, 36, basic)))).rejects.toThrow(/BatchedMesh/);
  await expect(merge(new Group().add(new Line(new BoxGeometry(), basic)))).rejects.toThrow(/is a Line; only meshes merge/);
  await expect(merge(new Group().add(new LOD().addLevel(new Mesh(new BoxGeometry(), basic))))).rejects.toThrow(/is a LOD/);
  const dimmed = new MeshStandardMaterial({ name: "dimmed", envMapIntensity: 0.1 });
  await expect(merge(new Group().add(new Mesh(new BoxGeometry(), dimmed)))).rejects.toThrow(/"dimmed" has envMapIntensity 0.1/);
  const tagged = new MeshStandardMaterial({ name: "tagged", userData: { at: new Vector3() } });
  await expect(merge(new Group().add(new Mesh(new BoxGeometry(), tagged)))).rejects.toThrow(/"tagged" has userData that is not plain JSON/);
});

test("merges a mesh of one material whole, whatever its geometry's groups, as three draws it", async () => {
  const grouped = new BoxGeometry();
  grouped.clearGroups();
  grouped.addGroup(0, 6, 0);
  const merged = await merge(new Group().add(new Mesh(grouped, new MeshStandardMaterial())));
  expect(merged.children.map((child) => (child instanceof Mesh ? triangles(child.geometry) : 0))).toEqual([12]);
});

test("tells the AO bake how much of each alpha-tested triangle alpha testing keeps", async () => {
  let shares: (Float32Array | null)[] = [];
  await build(scene(), renderer, async ({ batches, coverage }) => {
    shares = coverage;
    return { batches, baked: { kind: "ao", map: null } };
  });

  // The two leaves, whose map is a checker of opaque and clear squares; the other batches test no alpha.
  const cut = shares.filter((share) => share !== null);
  expect(shares).toHaveLength(8);
  expect(cut).toHaveLength(2);
  for (const share of cut) for (const kept of share) expect(kept).toBeCloseTo(0.5, 1);
});

test("reflects the rooms the last reflect gives, its materials compiling again", async () => {
  // An inside without a map, every batch at the light of its vertices' defaults.
  const merged = await merge(scene(), { kind: "light", map: null });
  const [mesh] = merged.children;
  const material = mesh instanceof Mesh ? mesh.material : null;
  if (!(material instanceof MergedMaterial)) throw new Error("the merged mesh draws no table");
  const stage = new Scene().add(merged);
  const camera = new PerspectiveCamera();
  const keys = [material.customProgramCacheKey()];
  // Twenty rooms, more than the 16 textures a shader may bind on many devices, share one texture.
  const rooms = Array.from({ length: 20 }, (_, i): ReflectionCapture => ({ box: [i, 0, 0, i + 1, 1, 1] }));
  const sets: ReflectionCapture[][] = [[{ box: [-2, 0, -2, 2, 2, 2], position: [1, 1.5, 1] }], rooms];
  const device = deviceOf(renderer);
  for (const captures of sets) {
    merged.reflect(captures);
    keys.push(material.customProgramCacheKey());
    device.pushErrorScope("validation");
    await renderer.compileAsync(stage, camera);
    expect(await device.popErrorScope()).toBeNull();
  }
  expect(new Set(keys).size).toBe(3);
  expect(() => merged.reflect([])).toThrow(/at least one room/);
  expect(() => merged.reflect([{ box: [0, 0, 0, 1, 1, 1], position: [2, 0, 0] }])).toThrow(/position must be \[x, y, z\] in its box/);
  merged.dispose();
});

test("draws its colour and the depth drawn first from positions invariant across their pipelines", async () => {
  const merged = await merge(new Group().add(new Mesh(new SphereGeometry(1, 32, 16), new MeshStandardMaterial())));
  const [mesh] = merged.children;
  // Its depth, drawn first.
  expect(mesh.children).toHaveLength(1);
  const device = deviceOf(renderer);
  const create = device.createShaderModule.bind(device);
  const vertex: string[] = [];
  device.createShaderModule = (descriptor) => {
    if (descriptor.code.includes("@vertex")) vertex.push(descriptor.code);
    return create(descriptor);
  };
  try {
    await renderer.compileAsync(new Scene().add(merged), new PerspectiveCamera());
  } finally {
    device.createShaderModule = create;
  }
  // The merged material's and its depth material's.
  expect(vertex.length).toBeGreaterThanOrEqual(2);
  for (const code of vertex) expect(code).toMatch(/@invariant @builtin\( position \)/);
  merged.dispose();
});

test("lights an inside's vertices by the lamplight they carry, in its colour", async () => {
  // A white box whose every vertex carries no sky light and red lamplight.
  const merged = await merge(new Group().add(new Mesh(new BoxGeometry(), new MeshStandardMaterial())), { kind: "light", map: null }, [0, 1, 0, 0]);
  const camera = new PerspectiveCamera(40, 1, 0.1, 10);
  camera.position.set(0, 0, 3);
  const target = new RenderTarget(8, 8);
  renderer.setRenderTarget(target);
  renderer.render(new Scene().add(merged), camera);
  renderer.setRenderTarget(null);
  const [r, g, b] = await renderer.readRenderTargetPixelsAsync(target, 4, 4, 1, 1);
  expect(r).toBeGreaterThan(40);
  expect(Math.max(g, b)).toBeLessThan(r / 8);
  target.dispose();
  merged.dispose();
});
