import { deviceOf } from "@drawcall/bindless";
import {
  MergedMaterial,
  MergedMesh,
  NO_PROBE,
  ReflectionProbe,
  blockFormatOf,
  partition,
  type Baked,
  type TextureData,
  type TextureImage,
} from "@drawcall/merge";
import { build, capture } from "@drawcall/merge/build";
import { color } from "three/tsl";
import {
  AmbientLight,
  BatchedMesh,
  Box3,
  BoxGeometry,
  DirectionalLight,
  HemisphereLight,
  InstancedMesh,
  Matrix4,
  PlaneGeometry,
  DoubleSide,
  FrontSide,
  Float32BufferAttribute,
  Group,
  LOD,
  Line,
  Mesh,
  MeshBasicMaterial,
  PerspectiveCamera,
  PointLight,
  RenderTarget,
  Scene,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  MeshStandardNodeMaterial,
  SkinnedMesh,
  Vector3,
  WebGPURenderer,
  type BufferGeometry,
  type Object3D,
  type Side,
} from "three/webgpu";
import { afterAll, expect, test } from "vitest";
import { checker, scene } from "./scene.ts";

const renderer = new WebGPURenderer();
await renderer.init();
afterAll(() => {
  target.dispose();
  renderer.dispose();
});

const format = blockFormatOf(deviceOf(renderer).features);
/** `images` as table textures of zeroed blocks, 16 bytes per 4x4 block of each level. */
const blank = (images: TextureImage[]): TextureData[] =>
  images.map(({ pixels, levels, opaque, ...image }) => ({
    ...image,
    levels: Array.from({ length: levels }, (_, level) => {
      const blocks = (side: number) => Math.ceil(Math.max(1, side >> level) / 4);
      return new Uint8Array(blocks(image.width) * blocks(image.height) * 16);
    }),
  }));

/**
 * `object` merged, its textures blocks of zeros: these tests look at what merging makes, and the loader's tests at how
 * textures are compressed and drawn. With `baked`, as though baked so, every vertex of a table batch taking `values`.
 * Its reflection probes are captured `resolution` texels a face. Each batch's positions are relative to the centre of
 * its bounds, as stored.
 */
const merge = async (object: Object3D, baked: Baked | null = null, values: number[] = [], resolution = 16) => {
  const built = await build(object, renderer);
  for (const batch of built.batches) {
    batch.origin = new Box3().setFromArray(batch.position).getCenter(new Vector3()).toArray();
    batch.position.forEach((value, i) => (batch.position[i] = value - batch.origin[i % 3]));
    if (values.length && batch.materialId)
      batch.baked = Float32Array.from({ length: batch.materialId.length * values.length }, (_, i) => values[i % values.length]);
  }
  const data = { ...built, baked: baked ? [baked] : built.baked, format, textures: blank(built.images) };
  const { probes } = data;
  return MergedMesh.parts(probes ? { ...data, probes: { ...probes, faces: await capture(data, renderer, resolution) } } : data)[0];
};
const triangles = (geometry: BufferGeometry) => (geometry.index?.count ?? 0) / 3;
const target = new RenderTarget(16, 16);
const camera = new PerspectiveCamera(10, 1, 0.1, 100);
/** The colour `object`, drawn alone, shows at (`x`, 0, 0), seen from 1.5 m over and 0.3 m in front of (`from`, 0, 0). */
const look = async (object: Object3D, x: number, from = x) => {
  camera.position.set(from, 1.5, 0.3);
  camera.lookAt(x, 0, 0);
  renderer.setRenderTarget(target);
  renderer.render(new Scene().add(object), camera);
  renderer.setRenderTarget(null);
  return renderer.readRenderTargetPixelsAsync(target, 8, 8, 1, 1);
};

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
  for (const name of ["position", "normal", "uv", "color", "materialId"])
    expect(table.geometry.getAttribute(name).count).toBe(table.geometry.getAttribute("position").count);
  merged.dispose();
});

test("refuses what it cannot merge, naming it", async () => {
  const nodes = new MeshStandardNodeMaterial({ name: "grime" });
  nodes.colorNode = color("#ff0000");
  await expect(merge(new Group().add(new Mesh(new BoxGeometry(), nodes)))).rejects.toThrow(/material "grime" sets colorNode/);
  const basic = new MeshBasicMaterial({ name: "decal", map: checker(4, 1, [0, 0, 0, 255], [255, 255, 255, 255], true) });
  await expect(merge(new Group().add(new Mesh(new BoxGeometry(), basic)))).rejects.toThrow(
    /in "Mesh", material "decal" is a MeshBasicMaterial, not a standard material, and has map; only table materials keep textures/,
  );
  const lacquer = new MeshPhysicalMaterial({ name: "lacquer", clearcoat: 1, map: checker(4, 1, [0, 0, 0, 255], [255, 255, 255, 255], true) });
  await expect(merge(new Group().add(new Mesh(new BoxGeometry(), lacquer)))).rejects.toThrow(
    /in "Mesh", material "lacquer" has the physical features clearcoat, beyond a standard material's, and has map; only table materials keep textures/,
  );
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
  await build(scene(), renderer, async ({ parts }) => {
    shares = parts[0].coverage;
    return { parts: parts.map(({ batches }) => ({ batches, baked: { light: false, ao: true, maps: null } })), maps: [] };
  });

  // The two leaves, whose map is a checker of opaque and clear squares; the other batches test no alpha.
  const cut = shares.filter((share) => share !== null);
  expect(shares).toHaveLength(8);
  expect(cut).toHaveLength(2);
  for (const share of cut) for (const kept of share) expect(kept).toBeCloseTo(0.5, 1);
});

test("lights the triangles whose centre lies in a reflection probe's box by its baked cubemap, and the rest by the scene's environment", async () => {
  // Three mirror floors: in a room whose ceiling glows red, its probe 1 m over the floor, in one whose ceiling glows
  // blue at x = -4, double-sided so that it is a draw of its own, from its own origin, and outside both at x = 4.
  const mirror = (side: Side) => new MeshStandardMaterial({ metalness: 1, roughness: 0, side });
  const glow = (color: string, side: Side) => new MeshStandardMaterial({ color: "black", emissive: color, side });
  const room = new Group().add(
    new Mesh(new PlaneGeometry(2, 2).rotateX(-Math.PI / 2), mirror(FrontSide)),
    new Mesh(new PlaneGeometry(2, 2).rotateX(Math.PI / 2).translate(0, 2, 0), glow("red", FrontSide)),
    new Mesh(new PlaneGeometry(2, 2).rotateX(-Math.PI / 2).translate(-4, 0, 0), mirror(DoubleSide)),
    new Mesh(new PlaneGeometry(2, 2).rotateX(Math.PI / 2).translate(-4, 2, 0), glow("blue", DoubleSide)),
    new Mesh(new PlaneGeometry(2, 2).rotateX(-Math.PI / 2).translate(4, 0, 0), mirror(FrontSide)),
  );
  const probe = new ReflectionProbe(new Box3(new Vector3(-1, 0, -1), new Vector3(1, 2, 1)));
  probe.position.y = 1;
  const merged = await merge(room.add(probe, new ReflectionProbe(new Box3(new Vector3(-5, 0, -1), new Vector3(-3, 2, 1)))));
  const [r, g, b] = await look(merged, 0);
  expect(r).toBeGreaterThan(100);
  expect(Math.max(g, b)).toBeLessThan(r / 8);
  const [red, green, blue] = await look(merged, -4);
  expect(blue).toBeGreaterThan(100);
  expect(Math.max(red, green)).toBeLessThan(blue / 8);
  // The floor outside, without an environment, reflects nothing.
  expect(Math.max(...(await look(merged, 4)).slice(0, 3))).toBeLessThan(8);
  // The room's open side, as the floor reflects it low, shows the scene's sky as bright as the scene's light.
  const side = async (light: number) => {
    camera.position.set(0, 0.3, 0.9);
    camera.lookAt(0, 0, -0.5);
    renderer.setRenderTarget(target);
    renderer.render(new Scene().add(merged, new AmbientLight("white", light)), camera);
    renderer.setRenderTarget(null);
    return renderer.readRenderTargetPixelsAsync(target, 8, 8, 1, 1);
  };
  expect((await side(0))[1]).toBeLessThan(8);
  expect((await side(1))[1]).toBeGreaterThan(30);
  merged.dispose();
});

test("reflects in each triangle the probe of the box its centre lies in, of boxes that touch", async () => {
  // One mirror floor under two rooms whose boxes meet at x = 1, its ceiling glowing red over the first and blue over the
  // second: the floor's corners on the wall are as near one box as the other.
  const glow = (color: string, x: number) =>
    new Mesh(new PlaneGeometry(2, 2).rotateX(Math.PI / 2).translate(x, 2, 0), new MeshStandardMaterial({ color: "black", emissive: color }));
  const floor = new Mesh(new PlaneGeometry(4, 2, 2, 1).rotateX(-Math.PI / 2).translate(1, 0, 0), new MeshStandardMaterial({ metalness: 1, roughness: 0 }));
  const probes = [0, 2].map((x) => new ReflectionProbe(new Box3(new Vector3(x - 1, 0, -1), new Vector3(x + 1, 2, 1))));
  const merged = await merge(new Group().add(floor, glow("red", 0), glow("blue", 2), ...probes));
  const [red, blue] = [await look(merged, 0), await look(merged, 2)];
  expect(red[0]).toBeGreaterThan(100);
  expect(Math.max(red[1], red[2])).toBeLessThan(red[0] / 8);
  expect(blue[2]).toBeGreaterThan(100);
  expect(Math.max(blue[0], blue[1])).toBeLessThan(blue[2] / 8);
  merged.dispose();
});

test("draws merged meshes differing only in place and probes by the same shaders, each lit by its own probes", async () => {
  // A mirror floor in a probe's box under a ceiling glowing red at x = 0, and one under blue at x = 4.
  const room = (x: number, glow: string) =>
    new Group().add(
      new Mesh(new PlaneGeometry(2, 2).rotateX(-Math.PI / 2).translate(x, 0, 0), new MeshStandardMaterial({ metalness: 1, roughness: 0 })),
      new Mesh(new PlaneGeometry(2, 2).rotateX(Math.PI / 2).translate(x, 2, 0), new MeshStandardMaterial({ color: "black", emissive: glow })),
      new ReflectionProbe(new Box3(new Vector3(x - 1, 0, -1), new Vector3(x + 1, 2, 1))),
    );
  const [red, blue] = [await merge(room(0, "red")), await merge(room(4, "blue"))];
  expect((await look(red, 0))[0]).toBeGreaterThan(100);
  const device = deviceOf(renderer);
  const create = device.createShaderModule.bind(device);
  const created: string[] = [];
  device.createShaderModule = (descriptor) => {
    created.push(descriptor.code);
    return create(descriptor);
  };
  try {
    const [r, g, b] = await look(blue, 4);
    expect(b).toBeGreaterThan(100);
    expect(Math.max(r, g)).toBeLessThan(b / 8);
  } finally {
    device.createShaderModule = create;
  }
  expect(created).toEqual([]);
  red.dispose();
  blue.dispose();
});

test("reflects its probes in a clone and in instanced copies, placed and turned", async () => {
  // A mirror floor in a room whose ceiling glows red.
  const mirror = new MeshStandardMaterial({ metalness: 1, roughness: 0 });
  const glow = new MeshStandardMaterial({ color: "black", emissive: "red" });
  const room = new Group().add(
    new Mesh(new PlaneGeometry(2, 2).rotateX(-Math.PI / 2), mirror),
    new Mesh(new PlaneGeometry(2, 2).rotateX(Math.PI / 2).translate(0, 2, 0), glow),
  );
  const probe = new ReflectionProbe(new Box3(new Vector3(-1, 0, -1), new Vector3(1, 2, 1)));
  probe.position.set(0.3, 1, 0.2);
  const merged = await merge(room.add(probe));
  // The clone turned a quarter, and the draw as copies of an InstancedMesh, the first turned a quarter at x = 10.
  const clone = merged.clone();
  clone.rotation.y = Math.PI / 2;
  expect(clone.materials).toBe(merged.materials);
  const [draw] = merged.children.filter((child) => child instanceof Mesh);
  const copies = new InstancedMesh(draw.geometry, draw.material, 2);
  const turned = new Matrix4().makeRotationY(Math.PI / 2).setPosition(10, 0, 0);
  copies.setMatrixAt(0, turned.multiply(new Matrix4().makeTranslation(draw.position)));
  copies.setMatrixAt(1, new Matrix4().makeTranslation(-10, 0, 0).multiply(new Matrix4().makeTranslation(draw.position)));
  for (const [object, x] of [
    [clone, 0],
    [copies, 10],
    [copies, -10],
  ] as const) {
    const [r, g, b] = await look(object, x, x + 0.2);
    expect(r).toBeGreaterThan(100);
    expect(Math.max(g, b)).toBeLessThan(r / 8);
  }
  merged.dispose();
});

test("merges a list of parts apart, handing the bake each part's userData.bake, and fails on a part that draws nothing", async () => {
  const material = (name: string) => new MeshStandardMaterial({ name });
  const floor = new Mesh(new PlaneGeometry(2, 2).rotateX(-Math.PI / 2), material("floor"));
  const wall = new Mesh(new PlaneGeometry(2, 2).translate(0, 1, -1), material("wall"));
  // The wall's part holds the lamp, which bakes for both.
  const outside = Object.assign(new Group().add(wall, new PointLight()), { name: "outside", userData: { bake: { light: false } } });
  let handed: unknown[] = [];
  const built = await build([floor, outside], renderer, async ({ parts, lights }) => {
    handed = [...parts.map(({ name, bake }) => [name, bake]), lights.length];
    return { parts: parts.map(({ batches }) => ({ batches, baked: { light: false, ao: false, maps: null } })), maps: [] };
  });
  expect(handed).toEqual([["part 0", undefined], ['part 1 "outside"', { light: false }], 1]);
  expect(built.listed).toBe(true);
  expect(built.batches.map(({ part, materialId }) => [part, [...new Set(materialId)].map((id) => built.materials[id].name)])).toEqual([
    [0, ["floor"]],
    [1, ["wall"]],
  ]);
  expect((await build(floor, renderer)).listed).toBe(false);
  await expect(build([], renderer)).rejects.toThrow(/the source gives no parts/);
  await expect(build([floor, new Group().add(new PointLight())], renderer)).rejects.toThrow(/part 1 has no visible meshes/);
  await expect(build([outside, wall], renderer)).rejects.toThrow(/part 1 is also part 0 or inside it/);
});

test("partitions a source's triangles by the first filter that accepts each, keeping each mesh but the vertices it leaves", () => {
  const floor = new Mesh(new PlaneGeometry(2, 2, 2, 1).rotateX(-Math.PI / 2), new MeshStandardMaterial());
  Object.assign(floor, { name: "floor", userData: { kind: "oak" }, castShadow: true });
  floor.position.set(10, 0, 0);
  // Under a parent turned around, at x = -10 in the world; its half towards -x, by place in world space, and the rest.
  const turned = new Group().add(floor);
  turned.rotation.y = Math.PI;
  const [west, rest] = partition(turned, [(triangle) => triangle.getMidpoint(new Vector3()).x < -10, () => true]);
  for (const [part, xs] of [
    [west, [-11, -10]],
    [rest, [-10, -9]],
  ] as const) {
    const [mesh] = part.children;
    if (!(mesh instanceof Mesh)) throw new Error("the part holds no mesh");
    expect([mesh.name, mesh.userData, mesh.castShadow]).toEqual(["floor", { kind: "oak" }, true]);
    expect(mesh.material).toBe(floor.material);
    expect(mesh.geometry.getAttribute("position").count).toBe(4);
    mesh.updateMatrixWorld();
    const world = mesh.geometry.clone().applyMatrix4(mesh.matrixWorld);
    world.computeBoundingBox();
    expect([world.boundingBox?.min.x, world.boundingBox?.max.x].map((x) => +(x ?? NaN).toFixed(6))).toEqual(xs);
  }
  expect(() => partition(floor, [(triangle) => triangle.getMidpoint(new Vector3()).x < -10])).toThrow(/accept no triangle of "floor"/);
  // A mesh whose matrix three does not update keeps its place; one sheared by its parent is refused.
  floor.matrixAutoUpdate = false;
  const [kept] = partition(turned, [() => true]);
  kept.children[0].updateMatrixWorld();
  expect(kept.children[0].matrixWorld.elements.map((x) => +x.toFixed(6))).toEqual(floor.matrixWorld.elements.map((x) => +x.toFixed(6)));
  const sheared = new Group().add(new Group().add(new Mesh(new BoxGeometry(), new MeshStandardMaterial())));
  sheared.scale.set(2, 1, 1);
  sheared.children[0].rotation.z = 1;
  expect(() => partition(sheared, [() => true])).toThrow(/"Mesh" is sheared/);
  const several = new Mesh(new BoxGeometry(), [new MeshStandardMaterial(), new MeshStandardMaterial()]);
  expect(() => partition(several, [() => true])).toThrow(/has several; make a mesh per material/);
});

test("gives a triangle past a reflection probe's box the probe only where it faces it", async () => {
  const probe = new ReflectionProbe(new Box3(new Vector3(0, 0, 0), new Vector3(2, 2, 2)));
  probe.position.set(1, 1, 1);
  // A wall's faces just past the room's box: the inner one faces the probe and takes it, the outer one faces away.
  const face = (name: string, turn: number, x: number) =>
    new Mesh(new PlaneGeometry(2, 2).rotateY(turn).translate(x, 1, 1), new MeshStandardMaterial({ name }));
  const built = await build(new Group().add(face("inner", -Math.PI / 2, 2.1), face("outer", Math.PI / 2, 2.2), probe), renderer);
  const [{ index, materialId, probe: taken }] = built.batches;
  const probes = new Map(Array.from(index, (v) => [built.materials[materialId?.[v] ?? 0].name, taken?.[v] ?? NO_PROBE]));
  expect(probes).toEqual(
    new Map([
      ["inner", 0],
      ["outer", NO_PROBE],
    ]),
  );
});

test("binds one texture for every reflection probe's cubemap, more than a shader's 16", async () => {
  const room = new Group().add(new Mesh(new BoxGeometry(), new MeshStandardMaterial()));
  for (let i = 0; i < 17; i++) room.add(new ReflectionProbe(new Box3(new Vector3(i, 0, 0), new Vector3(i + 1, 1, 1))));
  // Their cubemaps as though captured, a texel a face: what is bound matters here, not what is in it.
  const built = await build(room, renderer);
  const probes = built.probes && { ...built.probes, faces: { size: 1, skip: 0, lods: 0, levels: built.probes.boxes.map(() => [new Uint16Array(12 * 4)]) } };
  const [merged] = MergedMesh.parts({ ...built, probes, format, textures: blank(built.images) });
  const device = deviceOf(renderer);
  device.pushErrorScope("validation");
  await renderer.compileAsync(new Scene().add(merged), new PerspectiveCamera());
  expect(await device.popErrorScope()).toBeNull();
  merged.dispose();
});

test("refuses lights it cannot bake and probes outside their boxes", async () => {
  const box = () => new Mesh(new BoxGeometry(), new MeshStandardMaterial());
  await expect(build(new Group().add(box(), new DirectionalLight()), renderer)).rejects.toThrow(/add the sun, hemisphere, ambient and other lights/);
  // The scene's own sky lights a merged mesh, through its AO.
  await expect(build(new Group().add(box(), new HemisphereLight()), renderer)).rejects.toThrow(/HemisphereLight; only point and spot lights bake/);
  await expect(build(new Group().add(box(), new PointLight()), renderer)).rejects.toThrow(/has lights, which only a bake takes/);
  const probe = new ReflectionProbe(new Box3(new Vector3(0, 0, 0), new Vector3(1, 1, 1)));
  probe.position.set(2, 0, 0);
  await expect(build(new Group().add(box(), probe), renderer)).rejects.toThrow(/stands outside its box/);
});

test("lights its vertices by the baked light they carry, in its colour", async () => {
  // A white box whose every vertex carries red light.
  const merged = await merge(new Group().add(new Mesh(new BoxGeometry(), new MeshStandardMaterial())), { light: true, ao: false, maps: null }, [1, 0, 0]);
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

test("binds at most the 8 vertex buffers WebGPU allows, whatever a batch carries", async () => {
  // A double-sided, vertex-coloured, normal-mapped box, its maps blocks of zeros, its light baked in a map and its light and AO at its vertices,
  // both sides: every vertex attribute a batch can have.
  const box = new BoxGeometry();
  box.setAttribute("color", new Float32BufferAttribute(new Array(box.attributes.position.count * 3).fill(1), 3));
  const material = new MeshStandardMaterial({
    side: DoubleSide,
    vertexColors: true,
    normalMap: checker(8, 4, [128, 128, 255, 255], [128, 128, 255, 255], false),
  });
  const built = await build(new Group().add(new Mesh(box, material)), renderer);
  const batch = built.batches.find((b) => b.materialId);
  if (!batch) throw new Error("no table batch");
  const vertices = batch.position.length / 3;
  // Red light and open sky at every vertex, front and back, over a map they override.
  const values = Float32Array.from({ length: vertices * 7 }, (_, i) => [1, 0, 0, 1, 0, 0, 0][i % 7]);
  Object.assign(batch, {
    baked: values,
    bakedBack: values.slice(),
    bakedUv: new Uint16Array(vertices * 2),
    bakedBackUv: new Uint16Array(vertices * 2),
    probe: new Uint16Array(vertices),
  });
  const maps = { width: 4, height: 4, light: new Uint32Array(16), occlusion: new Uint16Array(16), bent: null };
  const [merged] = MergedMesh.parts({ ...built, baked: [{ light: true, ao: true, maps: 0 }], maps: [maps], format, textures: blank(built.images) });
  const mesh = merged.children.find((child) => child instanceof Mesh && child.material instanceof MergedMaterial);
  if (!(mesh instanceof Mesh)) throw new Error("no merged draw");
  const geometry: BufferGeometry = mesh.geometry;
  const attributes = Object.values(geometry.attributes);
  expect(attributes.length).toBeGreaterThan(8);
  expect(new Set(attributes.map((a) => ("data" in a ? a.data : a))).size).toBeLessThanOrEqual(8);
  // It draws: its pipeline is valid.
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
