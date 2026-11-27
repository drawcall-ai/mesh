import { bake as bakeWith } from "@drawcall/bake";
import type { Baking } from "@drawcall/bake/options";
import type { BakedMap, BatchData } from "@drawcall/merge";
import { BoxGeometry, BufferGeometry, DoubleSide, Float32BufferAttribute, FrontSide, PlaneGeometry, SphereGeometry } from "three";
import { expect, test } from "vitest";

/** A table batch of `geometry`, every vertex of material `id`. */
function batchOf(geometry: BufferGeometry, id: number, transparent = false, side: number = FrontSide): BatchData {
  const array = (name: string) => Float32Array.from(geometry.getAttribute(name).array);
  const count = geometry.getAttribute("position").count;
  return {
    material: { state: { transparent, side } },
    position: array("position"),
    normal: array("normal"),
    tangent: null,
    uv: array("uv"),
    color: null,
    materialId: new Uint16Array(count).fill(id),
    bakedUv: null,
    bakedBackUv: null,
    baked: null,
    lamplight: null,
    origin: [0, 0, 0],
    index: Uint32Array.from(geometry.index?.array ?? []),
  };
}

const adapter = await navigator.gpu.requestAdapter();
if (!adapter) throw new Error("no WebGPU adapter");
const device = await adapter.requestDevice();
device.addEventListener("uncapturederror", (e) => console.log("GPUERR", (e as GPUUncapturedErrorEvent).error.message));
/** `batches` baked with `options`, every triangle whole. */
/** Outside, AO within a metre at 50 texels a metre, in a scene in metres. */
const OUTSIDE: Baking = { unit: 1, density: 50, outside: { radius: 1 } };
const bake = (batches: BatchData[], baking = OUTSIDE) =>
  bakeWith({ batches, coverage: batches.map(() => null), albedo: batches.map((): [number, number, number] => [1, 1, 1]), lights: [] }, device, baking);

/** AO byte `byte` of the map or a vertex, on its square-root curve. */
const stored = (byte: number) => byte / 255;

/**
 * The AO, from 0 to 1, of side `side` (0 the front, 1 the back) at vertex `v` of `batch`: the map's there, filtered as
 * the GPU does, times the vertex's own, squared back.
 */
const aoAt = ({ width, height, channels, levels: [texels] }: BakedMap, batch: BatchData, v: number, side = 0) => {
  const { baked } = batch;
  const bakedUv = (side ? batch.bakedBackUv : null) ?? batch.bakedUv;
  if (!baked) throw new Error("the batch has no AO");
  // A batch of dense meshes alone takes its AO at its vertices.
  if (!bakedUv) return stored(baked[4 * v + side]) ** 2;
  const [x, y] = [width, height].map((size, k) => (bakedUv[2 * v + k] / 65535) * size - 0.5);
  const [x0, y0] = [Math.floor(x), Math.floor(y)];
  const texel = (tx: number, ty: number) =>
    texels[channels * (Math.min(height - 1, Math.max(0, ty)) * width + Math.min(width - 1, Math.max(0, tx))) + channels - 1];
  const [fx, fy] = [x - x0, y - y0];
  const filtered = (texel(x0, y0) * (1 - fx) + texel(x0 + 1, y0) * fx) * (1 - fy) + (texel(x0, y0 + 1) * (1 - fx) + texel(x0 + 1, y0 + 1) * fx) * fy;
  return (stored(filtered) * stored(baked[4 * v + side])) ** 2;
};
const vertices = (batch: BatchData) =>
  Array.from({ length: batch.position.length / 3 }, (_, v) => ({ x: batch.position[3 * v], y: batch.position[3 * v + 1], z: batch.position[3 * v + 2], v }));

/** The AO, from 0 to 1, of side `side` at the point (x, z) of a horizontal `batch`, interpolated as the GPU does. */
const aoAtPoint = ({ width, height, channels, levels: [texels] }: BakedMap, batch: BatchData, x: number, z: number, side = 0) => {
  const { position: p, index, baked } = batch;
  const bakedUv = (side ? batch.bakedBackUv : null) ?? batch.bakedUv;
  if (!bakedUv || !baked) throw new Error("the batch has no AO");
  for (let t = 0; t < index.length; t += 3) {
    const [a, b, c] = [index[t], index[t + 1], index[t + 2]];
    const area = (p[3 * b] - p[3 * a]) * (p[3 * c + 2] - p[3 * a + 2]) - (p[3 * c] - p[3 * a]) * (p[3 * b + 2] - p[3 * a + 2]);
    const wb = ((x - p[3 * a]) * (p[3 * c + 2] - p[3 * a + 2]) - (p[3 * c] - p[3 * a]) * (z - p[3 * a + 2])) / area;
    const wc = ((p[3 * b] - p[3 * a]) * (z - p[3 * a + 2]) - (x - p[3 * a]) * (p[3 * b + 2] - p[3 * a + 2])) / area;
    if (wb < 0 || wc < 0 || wb + wc > 1) continue;
    const [u, v] = [0, 1].map((k) => ((1 - wb - wc) * bakedUv[2 * a + k] + wb * bakedUv[2 * b + k] + wc * bakedUv[2 * c + k]) / 65535);
    const corner = stored((1 - wb - wc) * baked[4 * a + side] + wb * baked[4 * b + side] + wc * baked[4 * c + side]);
    return (stored(texels[channels * (Math.floor(v * height) * width + Math.floor(u * width)) + channels - 1]) * corner) ** 2;
  }
  throw new Error(`no triangle of the batch covers ${x}, ${z}`);
};

test("bakes an AO map, darker where an occluder stands, keeping what the batches drew", async () => {
  // A 4 m floor of two triangles, a box standing on it, and a pane of glass over it.
  const floor = batchOf(new PlaneGeometry(4, 4).rotateX(-Math.PI / 2), 0);
  const box = batchOf(new BoxGeometry(0.4, 0.4, 0.4).translate(0, 0.2, 0), 1);
  const glass = batchOf(new PlaneGeometry(1, 1).translate(0, 0.5, 0), 2, true);
  const { batches, map } = await bake([floor, box, glass]);
  const [ground, , pane] = batches;
  expect(pane).toBe(glass);
  // Two centimetres a texel: the floor and the box cover about 18 m², which xatlas packs into a map of some 65k texels.
  expect(map.width * map.height).toBeLessThan(2 * 18 * 50 ** 2);
  // Along the box's foot, compared with the floor's corners, more than a radius from it.
  expect(aoAtPoint(map, ground, 0.22, 0)).toBeLessThan(0.6);
  expect(aoAtPoint(map, ground, 1.9, 1.9)).toBeCloseTo(1, 5);
  // The floor is cut on the grid, every array interpolated: its uv still runs with position.
  for (const { x, z, v } of vertices(ground)) {
    expect(ground.uv?.[2 * v]).toBeCloseTo((x + 2) / 4, 5);
    expect(ground.uv?.[2 * v + 1]).toBeCloseTo((2 - z) / 4, 5);
  }
});

test("gives the faces of a solid sunk into another, where they are hidden, the AO of their visible part", async () => {
  // A post sunk into a slab: its sides' texels inside the slab are hidden, and would darken the sides above it.
  const slab = batchOf(new BoxGeometry(4, 0.2, 4).translate(0, -0.1, 0), 0);
  const post = batchOf(new BoxGeometry(0.2, 2, 0.2).translate(0, 0.9, 0), 1);
  const { batches, map } = await bake([slab, post]);
  const sunk = batches[1];
  const hidden = vertices(sunk).filter(({ y, v }) => sunk.normal[3 * v + 1] === 0 && y < -0.05);
  expect(hidden.length).toBeGreaterThan(0);
  // Traced from inside the slab they would read about 0; they take the AO of the visible side above instead.
  expect(Math.min(...hidden.map(({ v }) => aoAt(map, sunk, v)))).toBeGreaterThan(0.3);
});

test("gives the parts of a large surface that nothing comes near no texels of their own, since their AO is 1", async () => {
  const box = batchOf(new BoxGeometry(0.4, 0.4, 0.4).translate(0, 0.2, 0), 1);
  // One 40 m plane under the box, whose AO the box reaches only near it.
  const field = batchOf(new PlaneGeometry(40, 40).rotateX(-Math.PI / 2), 0);
  const { batches, map } = await bake([field, box]);
  // Unwrapped whole, the field alone would take 40² × 50² = 4M texels.
  expect(map.width * map.height).toBeLessThan(200_000);
  expect(aoAtPoint(map, batches[0], 15, -12)).toBeCloseTo(1, 5);
  // Halved finely only near the box: a 40 m grid of 4 m cells alone would take 200 triangles.
  expect(batches[0].index.length / 3).toBeLessThan(100);
  expect(aoAtPoint(map, batches[0], 0.22, 0)).toBeLessThan(0.6);
});

test("bakes a scene in centimetres as it does in metres, joining the sides of a T-junction", async () => {
  /** A 2 m wall on a floor, the wall's left triangle meeting a vertex of the two on its right inside its long edge. */
  const scene = (scale: number) => {
    const wall = new BufferGeometry();
    wall.setAttribute("position", new Float32BufferAttribute([0, 0, 0, 2, 0, 0, 0, 1, 0, 2, 1, 0, 1, 0.5, 0], 3));
    wall.setAttribute(
      "normal",
      new Float32BufferAttribute(
        Array.from({ length: 15 }, (_, i) => (i % 3 === 2 ? 1 : 0)),
        3,
      ),
    );
    wall.setAttribute("uv", new Float32BufferAttribute(new Array(10).fill(0), 2));
    wall.setIndex([0, 1, 2, 1, 3, 4, 4, 3, 2]);
    const floor = new PlaneGeometry(4, 4).rotateX(-Math.PI / 2);
    return [batchOf(floor.scale(scale, scale, scale), 0), batchOf(wall.scale(scale, scale, scale), 1)];
  };
  const metres = await bake(scene(1));
  const centimetres = await bake(scene(100), { ...OUTSIDE, unit: 0.01 });
  for (const { batches } of [metres, centimetres]) expect(batches[1].index.length / 3).toBe(4);
  // The floor in front of the wall, as dark at either scale.
  const [near, far] = [aoAtPoint(metres.map, metres.batches[0], 1, 0.15), aoAtPoint(centimetres.map, centimetres.batches[0], 100, 15)];
  expect(near).toBeLessThan(0.8);
  expect(Math.abs(near - far)).toBeLessThan(0.02);
});

test("gives a finely tessellated model its AO at its corners, with no charts of its own", async () => {
  // A ball of 1 cm triangles resting on a floor: charted, it alone would take tens of thousands of padded charts.
  const floor = batchOf(new PlaneGeometry(2, 2).rotateX(-Math.PI / 2), 0);
  const ball = batchOf(new SphereGeometry(0.25, 160, 80).translate(0, 0.25, 0), 1);
  const { batches, map } = await bake([floor, ball]);
  const baked = batches[1];
  // The ball, a mesh of small triangles, takes its AO at its vertices alone, with no places in the map.
  expect(baked.bakedUv).toBeNull();
  expect(map.width * map.height).toBeLessThan(50_000);
  const ao = vertices(baked).map(({ y, v }) => ({ y, ao: aoAt(map, baked, v) }));
  const mean = (list: { ao: number }[]) => list.reduce((sum, { ao }) => sum + ao, 0) / list.length;
  // Open above, darker where it meets the floor.
  expect(mean(ao.filter(({ y }) => y > 0.45))).toBeGreaterThan(0.9);
  expect(mean(ao.filter(({ y }) => y < 0.03))).toBeLessThan(0.5);
  // The ball's vertices split on its uv seam, at one position and normal, take one AO.
  const seen = new Map<string, number>();
  let split = 0;
  for (const { x, y, z, v } of vertices(baked)) {
    const key = [x, y, z].map((c) => Math.round(c * 1e5)).join() + [...baked.normal.subarray(3 * v, 3 * v + 3)].map((c) => Math.round(c * 1e3)).join();
    const other = seen.get(key);
    if (other === undefined) seen.set(key, v);
    else if (Math.round(x * 1e3) !== 0 || Math.round(z * 1e3) !== 0) {
      split++;
      expect(aoAt(map, baked, v)).toBe(aoAt(map, baked, other));
    }
  }
  expect(split).toBeGreaterThan(50);
  // The floor still has texels of its own, dark at the ball's foot.
  expect(aoAtPoint(map, batches[0], 0.26, 0)).toBeLessThan(0.75);
});

test("lets rays through an alpha-tested occluder as often as alpha testing cuts it out", async () => {
  // Two cards over a floor, a solid one and one alpha testing keeps a tenth of.
  const floor = batchOf(new PlaneGeometry(6, 3).rotateX(-Math.PI / 2), 0);
  const card = (x: number) => batchOf(new PlaneGeometry(0.8, 0.8).rotateX(Math.PI / 2).translate(x, 0.15, 0), 1);
  const [solid, cut] = [card(-1.5), card(1.5)];
  const { batches, map } = await bakeWith(
    {
      batches: [floor, solid, cut],
      coverage: [null, null, new Float32Array(2).fill(0.1)],
      albedo: [
        [1, 1, 1],
        [1, 1, 1],
        [1, 1, 1],
      ],
      lights: [],
    },
    device,
    OUTSIDE,
  );
  const [under, through] = [aoAtPoint(map, batches[0], -1.5, 0), aoAtPoint(map, batches[0], 1.5, 0)];
  expect(under).toBeLessThan(0.6);
  expect(through).toBeGreaterThan(under + 0.25);
});

test("bakes both sides of a double-sided surface, whichever way its normals point", async () => {
  // A box turned inside out, its triangles wound and its normals pointing inward, as some scans are.
  const inverted = new BoxGeometry(0.4, 0.4, 0.4, 4, 4, 4).translate(0, 0.2, 0);
  const index = inverted.index?.array ?? [];
  inverted.setIndex(Array.from(index, (_, i) => index[i % 3 === 1 ? i + 1 : i % 3 === 2 ? i - 1 : i]));
  const normal = inverted.getAttribute("normal");
  for (let v = 0; v < normal.count; v++) normal.setXYZ(v, -normal.getX(v), -normal.getY(v), -normal.getZ(v));
  // On a floor whose normals point down, as an exported floor's may, so that its front sees open air.
  const floor = batchOf(new PlaneGeometry(3, 3).rotateX(Math.PI / 2), 0, false, DoubleSide);
  const { batches, map } = await bake([floor, batchOf(inverted, 1, false, DoubleSide)]);
  const box = batches[1];
  // The inside of the box's top, its front, looks into the box; its back, which shows from outside, at the sky.
  const top = vertices(box).filter(({ x, y, z, v }) => y > 0.39 && Math.max(Math.abs(x), Math.abs(z)) < 0.15 && box.normal[3 * v + 1] < -0.5);
  expect(Math.max(...top.map(({ v }) => aoAt(map, box, v, 0)))).toBeLessThan(0.2);
  expect(Math.min(...top.map(({ v }) => aoAt(map, box, v, 1)))).toBeGreaterThan(0.75);
  // The floor's back, its top, keeps the contact shadow at the box's foot; its front, below, sees nothing.
  expect(aoAtPoint(map, batches[0], 0.22, 0, 1)).toBeLessThan(0.6);
  expect(aoAtPoint(map, batches[0], 0.22, 0, 0)).toBeCloseTo(1, 5);
});

/** A 6×6×3 m room facing in, lit only through a 2×2 m skylight in its ceiling, and `inside`. */
const room = (...inside: BatchData[]) => [
  batchOf(new PlaneGeometry(6, 6).rotateX(-Math.PI / 2), 0),
  ...[
    [0, -2, 6, 2],
    [0, 2, 6, 2],
    [-2, 0, 2, 2],
    [2, 0, 2, 2],
  ].map(([x, z, width, depth]) => batchOf(new PlaneGeometry(width, depth).rotateX(Math.PI / 2).translate(x, 3, z), 1)),
  ...[0, Math.PI / 2, Math.PI, -Math.PI / 2].map((turn) => batchOf(new PlaneGeometry(6, 3).translate(0, 1.5, -3).rotateY(turn), 1)),
  ...inside,
];

test("gives an inside the sky light reaching it through its openings, directly and off its surfaces, however far they are", async () => {
  const baking = (batches: BatchData[], inside: boolean, grey = 0.5) =>
    bakeWith(
      { batches, coverage: batches.map(() => null), albedo: [0, 1, 2].map((): [number, number, number] => [grey, grey, grey]), lights: [] },
      device,
      inside ? { unit: 1, density: 50, inside: { lamps: false } } : OUTSIDE,
    );
  const sky = (baked: Awaited<ReturnType<typeof baking>>, x: number, z: number) => aoAtPoint(baked.map, baked.batches[0], x, z);
  const inside = await baking(room(), true);
  // Under the skylight more than the cosine-weighted share of the sky a 2 m square shows 3 m up, about 0.12, as light
  // bounces in off the room; far less in a corner.
  const centre = sky(inside, 0, 0);
  expect(centre).toBeGreaterThan(0.13);
  expect(centre).toBeLessThan(0.4);
  expect(sky(inside, 2.7, 2.7)).toBeLessThan(centre / 2);
  // A white room is lighter than a grey one, a black one lit by the sky straight in alone.
  expect(sky(await baking(room(), true, 0.9), 2.7, 2.7)).toBeGreaterThan(sky(inside, 2.7, 2.7) * 1.5);
  expect(sky(await baking(room(), true, 0), 0, 0)).toBeLessThan(0.14);
  // Glass over the skylight lets the light in.
  const glazed = await baking(room(batchOf(new PlaneGeometry(2, 2).rotateX(Math.PI / 2).translate(0, 2.9, 0), 2, true)), true);
  expect(Math.abs(sky(glazed, 0, 0) - centre)).toBeLessThan(0.03);
  // Outside, AO reaches a radius alone: nothing within it, the floor's centre is open.
  expect(sky(await baking(room(), false), 0, 0)).toBeGreaterThan(0.95);
});

test("bakes an interior's lamps into a lightmap, direct light falling off and shadowed, and bounced", async () => {
  // A 2 W/sr point light 1 m over a floor, and a box between it and the floor 1.5 m to its right.
  const floor = batchOf(new PlaneGeometry(4, 4).rotateX(-Math.PI / 2), 0);
  const box = batchOf(new BoxGeometry(0.2, 0.2, 0.2).translate(0.75, 0.5, 0), 1);
  const light = { position: [0, 1, 0], color: [2, 2, 2], distance: 0, decay: 2, direction: [0, 0, 0], cone: [-2, -1] };
  const { batches, map } = await bakeWith(
    {
      batches: [floor, box],
      coverage: [null, null],
      albedo: [
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5],
      ],
      lights: [light],
    },
    device,
    { unit: 1, density: 50, inside: { lamps: true } },
  );
  const { lamplightScale } = map;
  if (lamplightScale === null) throw new Error("no light");
  const linear = (byte: number) => (byte / 255 <= 0.04045 ? byte / 255 / 12.92 : ((byte / 255 + 0.055) / 1.055) ** 2.4);
  const lit = ({ width, height }: BakedMap, batch: BatchData, x: number, z: number) => {
    const { position: p, index, bakedUv, lamplight: lit } = batch;
    if (!bakedUv) throw new Error("the batch is not in the map");
    for (let t = 0; t < index.length; t += 3) {
      const [a, b, c] = [index[t], index[t + 1], index[t + 2]];
      const area = (p[3 * b] - p[3 * a]) * (p[3 * c + 2] - p[3 * a + 2]) - (p[3 * c] - p[3 * a]) * (p[3 * b + 2] - p[3 * a + 2]);
      const wb = ((x - p[3 * a]) * (p[3 * c + 2] - p[3 * a + 2]) - (p[3 * c] - p[3 * a]) * (z - p[3 * a + 2])) / area;
      const wc = ((p[3 * b] - p[3 * a]) * (z - p[3 * a + 2]) - (x - p[3 * a]) * (p[3 * b + 2] - p[3 * a + 2])) / area;
      if (wb < 0 || wc < 0 || wb + wc > 1) continue;
      const [u, v] = [0, 1].map((k) => ((1 - wb - wc) * bakedUv[2 * a + k] + wb * bakedUv[2 * b + k] + wc * bakedUv[2 * c + k]) / 65535);
      const corner = lit ? linear((1 - wb - wc) * lit[4 * a] + wb * lit[4 * b] + wc * lit[4 * c]) : 1;
      return linear(map.levels[0][4 * (Math.floor(v * height) * width + Math.floor(u * width))]) * corner * lamplightScale;
    }
    throw new Error(`no triangle of the batch covers ${x}, ${z}`);
  };
  // Straight under the light 2 W/sr at 1 m; 1.5 m to its left, at √3.25 m and slanting, about 0.34.
  expect(lit(map, batches[0], 0, 0)).toBeCloseTo(2, 0);
  expect(Math.abs(lit(map, batches[0], -1.5, 0) - 0.34)).toBeLessThan(0.02);
  // In the box's shadow, only what the box's sides bounce.
  expect(lit(map, batches[0], 1.5, 0)).toBeLessThan(0.02);
});
