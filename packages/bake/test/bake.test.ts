import { bake as bakeWith } from "@drawcall/bake";
import type { Baking } from "@drawcall/bake/options";
import type { BakeInput, BakeOutput, BatchData } from "@drawcall/merge";
import { BoxGeometry, BufferGeometry, CylinderGeometry, DoubleSide, Float32BufferAttribute, FrontSide, PlaneGeometry, SphereGeometry } from "three";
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
    probe: null,
    bakedUv: null,
    bakedBackUv: null,
    baked: null,
    bakedBack: null,
    origin: [0, 0, 0],
    index: Uint32Array.from(geometry.index?.array ?? []),
  };
}

/** `geometries` as one, their indices following on. */
function joined(...geometries: BufferGeometry[]): BufferGeometry {
  const out = new BufferGeometry();
  for (const [name, size] of [
    ["position", 3],
    ["normal", 3],
    ["uv", 2],
  ] as const)
    out.setAttribute(
      name,
      new Float32BufferAttribute(
        geometries.flatMap((g) => Array.from(g.getAttribute(name).array)),
        size,
      ),
    );
  let offset = 0;
  out.setIndex(
    geometries.flatMap((g) => {
      const index = Array.from(g.index?.array ?? [], (v) => v + offset);
      offset += g.getAttribute("position").count;
      return index;
    }),
  );
  return out;
}

const adapter = await navigator.gpu.requestAdapter();
if (!adapter) throw new Error("no WebGPU adapter");
const device = await adapter.requestDevice();
device.addEventListener("uncapturederror", (event) => console.log("GPUERR", event.error.message));
/** AO at the default 25 texels a metre, in a scene in metres. */
const AO: Baking = { unit: 1, density: 25, ao: true, ground: null, emissive: false, resolution: 128 };
/**
 * `batches` baked as `baking` says, with the lamps given, of materials `grey`, black by default, which bounce nothing,
 * so that AO is the share of the sky the geometry leaves open, and glowing as `emission` gives per material, by default
 * not at all.
 */
const bake = async (
  batches: BatchData[],
  baking: Baking = AO,
  {
    grey = 0,
    coverage = batches.map((): Float32Array | null => null),
    lights = [] as BakeInput["lights"],
    portals = [] as BakeInput["portals"],
    emission = [0, 1, 2].map((): [number, number, number] => [0, 0, 0]),
  } = {},
) => {
  const albedo = [0, 1, 2].map((): [number, number, number] => [grey, grey, grey]);
  const baked = await bakeWith({ batches, coverage, albedo, emission, lights, portals }, device, baking);
  if (!baked) throw new Error("nothing was baked");
  return baked;
};

/** Channel `channel` of `baked`'s map at the normalized place (u, v), the texel there. */
const texelAt = ({ map }: BakeOutput, u: number, v: number, channel: number) => {
  if (!map) throw new Error("nothing was baked into a map");
  const channels = map.texels.length / (map.width * map.height);
  return map.texels[channels * (Math.floor(v * map.height) * map.width + Math.floor(u * map.width)) + channel];
};

/** The value of channel `channel` of side `side` (0 the front, 1 the back) at vertex `v` of `batch`, of its vertex or its texel. */
const valueAt = (baked: BakeOutput, batch: BatchData, v: number, side = 0, channel = 0) => {
  const values = side ? batch.bakedBack : batch.baked;
  const value = values?.[(values.length / (batch.position.length / 3)) * v + channel] ?? -1;
  if (value >= 0) return value;
  const uv = (side ? batch.bakedBackUv : null) ?? batch.bakedUv;
  if (!uv) throw new Error("the batch was not baked");
  return texelAt(baked, uv[2 * v] / 65535, uv[2 * v + 1] / 65535, channel);
};
/** The vertices a batch's triangles draw, with their positions. */
const vertices = (batch: BatchData) =>
  [...new Set(batch.index)].map((v) => ({ x: batch.position[3 * v], y: batch.position[3 * v + 1], z: batch.position[3 * v + 2], v }));

/** Channel `channel` of side `side` of the map at the point (x, z) of a horizontal `batch`. */
const valueAtPoint = (baked: BakeOutput, batch: BatchData, x: number, z: number, side = 0, channel = 0) => {
  const { position: p, index } = batch;
  const bakedUv = (side ? batch.bakedBackUv : null) ?? batch.bakedUv;
  if (!bakedUv) throw new Error("the batch is not in the map");
  for (let t = 0; t < index.length; t += 3) {
    const [a, b, c] = [index[t], index[t + 1], index[t + 2]];
    const area = (p[3 * b] - p[3 * a]) * (p[3 * c + 2] - p[3 * a + 2]) - (p[3 * c] - p[3 * a]) * (p[3 * b + 2] - p[3 * a + 2]);
    const wb = ((x - p[3 * a]) * (p[3 * c + 2] - p[3 * a + 2]) - (p[3 * c] - p[3 * a]) * (z - p[3 * a + 2])) / area;
    const wc = ((p[3 * b] - p[3 * a]) * (z - p[3 * a + 2]) - (x - p[3 * a]) * (p[3 * b + 2] - p[3 * a + 2])) / area;
    if (wb < 0 || wc < 0 || wb + wc > 1) continue;
    const [u, v] = [0, 1].map((k) => ((1 - wb - wc) * bakedUv[2 * a + k] + wb * bakedUv[2 * b + k] + wc * bakedUv[2 * c + k]) / 65535);
    return texelAt(baked, u, v, channel);
  }
  throw new Error(`no triangle of the batch covers ${x}, ${z}`);
};

test("bakes an AO map, darker where an occluder stands, keeping what the batches drew", async () => {
  // A 4 m floor of two triangles, a box standing on it, and a pane of glass over it.
  const floor = batchOf(new PlaneGeometry(4, 4).rotateX(-Math.PI / 2), 0);
  const box = batchOf(new BoxGeometry(0.4, 0.4, 0.4).translate(0, 0.2, 0), 1);
  const glass = batchOf(new PlaneGeometry(1, 1).translate(0, 0.5, 0), 2, true);
  const baked = await bake([floor, box, glass]);
  const { batches } = baked;
  const [ground, , pane] = batches;
  expect(pane).toBe(glass);
  // Four centimetres a texel: the floor and the box cover about 17 m², which xatlas packs into a map of some 11k texels.
  expect((baked.map?.width ?? 0) * (baked.map?.height ?? 0)).toBeLessThan(2 * 17 * 25 ** 2);
  // Along the box's foot, compared with the floor's corners, far from it.
  expect(valueAtPoint(baked, ground, 0.22, 0)).toBeLessThan(0.6);
  expect(valueAtPoint(baked, ground, 1.9, 1.9)).toBeGreaterThan(0.97);
  // Every array follows the floor's new vertices: its uv still runs with position.
  for (const { x, z, v } of vertices(ground)) {
    expect(ground.uv?.[2 * v]).toBeCloseTo((x + 2) / 4, 5);
    expect(ground.uv?.[2 * v + 1]).toBeCloseTo((2 - z) / 4, 5);
  }
});

test("gives the faces of a solid sunk into another, where they are hidden, the AO of their visible part", async () => {
  // A post sunk into a slab: its sides' texels inside the slab are hidden, and would darken the sides above it.
  const slab = batchOf(new BoxGeometry(4, 0.2, 4).translate(0, -0.1, 0), 0);
  const post = batchOf(new BoxGeometry(0.2, 2, 0.2).translate(0, 0.9, 0), 1);
  const baked = await bake([slab, post]);
  const { batches } = baked;
  const sunk = batches[1];
  const hidden = vertices(sunk).filter(({ y, v }) => sunk.normal[3 * v + 1] === 0 && y < -0.05);
  expect(hidden.length).toBeGreaterThan(0);
  // Traced from inside the slab they would read about 0; they take the AO of the visible side above instead.
  expect(Math.min(...hidden.map(({ v }) => valueAt(baked, sunk, v)))).toBeGreaterThan(0.3);
});

test("bakes a scene in centimetres as it does in metres", async () => {
  // A 2 m wall on a floor.
  const scene = (scale: number) => [
    batchOf(new PlaneGeometry(4, 4).rotateX(-Math.PI / 2).scale(scale, scale, scale), 0),
    batchOf(new PlaneGeometry(2, 1).translate(1, 0.5, 0).scale(scale, scale, scale), 1),
  ];
  const metres = await bake(scene(1));
  const centimetres = await bake(scene(100), { ...AO, unit: 0.01 });
  // The floor in front of the wall, as dark at either scale.
  const [near, far] = [valueAtPoint(metres, metres.batches[0], 1, 0.15), valueAtPoint(centimetres, centimetres.batches[0], 100, 15)];
  expect(near).toBeLessThan(0.8);
  expect(Math.abs(near - far)).toBeLessThan(0.02);
});

test("gives a finely tessellated model its AO at its vertices, alike across batches, beside texels of the rest", async () => {
  // A ball of 2.5 cm triangles resting on a floor, in one batch, and the ball again in another: charted, the ball alone
  // would take thousands of padded charts.
  const ball = new SphereGeometry(0.25, 64, 32).translate(0, 0.25, 0);
  const baked = await bake([batchOf(joined(new PlaneGeometry(2, 2).rotateX(-Math.PI / 2), ball), 0), batchOf(ball.clone(), 1)]);
  const { batches } = baked;
  const [both, again] = batches;
  // The ball takes its AO at its vertices, with no places in the map; the floor takes texels, dark at the ball's foot.
  expect(again.bakedUv).toBeNull();
  expect((baked.map?.width ?? 0) * (baked.map?.height ?? 0)).toBeLessThan(50_000);
  expect(valueAtPoint(baked, both, 0.26, 0)).toBeLessThan(0.75);
  const sphere = vertices(both).filter(({ v }) => (both.baked?.[v] ?? -1) >= 0);
  const ao = sphere.map(({ y, v }) => ({ y, ao: valueAt(baked, both, v) }));
  const mean = (list: { ao: number }[]) => list.reduce((sum, { ao }) => sum + ao, 0) / list.length;
  // Open above, darker where it meets the floor.
  expect(mean(ao.filter(({ y }) => y > 0.45))).toBeGreaterThan(0.9);
  expect(mean(ao.filter(({ y }) => y < 0.03))).toBeLessThan(0.5);
  // The ball's vertices split on its uv seam, at one position and normal, take one AO, as does the same vertex of the
  // other batch.
  const key = (batch: BatchData, v: number) =>
    [...batch.position.subarray(3 * v, 3 * v + 3), ...batch.normal.subarray(3 * v, 3 * v + 3)].map((c, k) => Math.round(c * (k < 3 ? 1e5 : 1e3))).join();
  const seen = new Map(vertices(again).map(({ v }) => [key(again, v), valueAt(baked, again, v)]));
  for (const { v } of sphere) expect(valueAt(baked, both, v)).toBe(seen.get(key(both, v)));
  expect(new Set(sphere.map(({ v }) => key(both, v))).size).toBeLessThan(sphere.length - 50);
});

test("lets rays through an alpha-tested occluder as often as alpha testing cuts it out", async () => {
  // Two cards over a floor, a solid one and one alpha testing keeps a tenth of.
  const floor = batchOf(new PlaneGeometry(6, 3).rotateX(-Math.PI / 2), 0);
  const card = (x: number) => batchOf(new PlaneGeometry(0.8, 0.8).rotateX(Math.PI / 2).translate(x, 0.15, 0), 1);
  const baked = await bake([floor, card(-1.5), card(1.5)], AO, { coverage: [null, null, new Float32Array(2).fill(0.1)] });
  const { batches } = baked;
  const [under, through] = [valueAtPoint(baked, batches[0], -1.5, 0), valueAtPoint(baked, batches[0], 1.5, 0)];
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
  const baked = await bake([floor, batchOf(inverted, 1, false, DoubleSide)]);
  const { batches } = baked;
  const box = batches[1];
  // The inside of the box's top, its front, looks into the box; its back, which shows from outside, at the sky.
  const top = vertices(box).filter(({ x, y, z, v }) => y > 0.39 && Math.max(Math.abs(x), Math.abs(z)) < 0.15 && box.normal[3 * v + 1] < -0.5);
  expect(Math.max(...top.map(({ v }) => valueAt(baked, box, v, 0)))).toBeLessThan(0.2);
  expect(Math.min(...top.map(({ v }) => valueAt(baked, box, v, 1)))).toBeGreaterThan(0.75);
  // The floor's back, its top, keeps the contact shadow at the box's foot; its front, below, sees nothing.
  expect(valueAtPoint(baked, batches[0], 0.22, 0, 1)).toBeLessThan(0.6);
  expect(valueAtPoint(baked, batches[0], 0.22, 0, 0)).toBeGreaterThan(0.99);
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
/** Light alone, at the default density. */
const LIGHT: Baking = { unit: 1, density: 25, ao: false, ground: null, emissive: false, resolution: 128 };

test("bakes AO as the share of a uniform sky's light reaching a room through its openings, directly and off its surfaces, and the way it leaves", async () => {
  /** AO's occlusion and bent direction at the floor's points (x, z) of `batches` of `grey` materials, 10 cm a texel. */
  const ao = async (batches: BatchData[], points: number[][], grey = 0) => {
    const baked = await bake(batches, { ...AO, density: 10 }, { grey });
    return points.map(([x, z]) => [0, 1, 2, 3].map((channel) => valueAtPoint(baked, baked.batches[0], x, z, 0, channel)));
  };
  // Under the skylight of a black room, the cosine-weighted share of the sky a 2 m square shows 3 m up, about 0.12,
  // leaving straight up; far less in a corner, leaving up through the skylight, toward the room's middle.
  const [[centre, ...up], [corner, x, , z]] = await ao(room(), [
    [0, 0],
    [2.7, 2.7],
  ]);
  expect(Math.abs(centre - 0.12)).toBeLessThan(0.015);
  expect(corner).toBeLessThan(centre / 2);
  expect(up[1]).toBeGreaterThan(0.9);
  expect(Math.max(x, z)).toBeLessThan(-0.2);
  // A grey room bounces more in, and most where the sky reaches only off the surfaces.
  const [[grey], [greyCorner]] = await ao(
    room(),
    [
      [0, 0],
      [2.7, 2.7],
    ],
    0.5,
  );
  expect(grey).toBeGreaterThan(centre + 0.015);
  expect(greyCorner).toBeGreaterThan(corner * 1.5);
  // Glass over the skylight lets the light in.
  const [[glazed]] = await ao(room(batchOf(new PlaneGeometry(2, 2).rotateX(Math.PI / 2).translate(0, 2.9, 0), 2, true)), [[0, 0]]);
  expect(Math.abs(glazed - centre)).toBeLessThan(0.015);
  // An open floor is open, its light leaving over the hemisphere, whose directions are 2/3 alike.
  const [[open, ...leaving]] = await ao([batchOf(new PlaneGeometry(4, 4).rotateX(-Math.PI / 2), 0)], [[0, 0]]);
  expect(open).toBeCloseTo(1, 5);
  expect(leaving[1]).toBeCloseTo(2 / 3, 1);
});

test("bakes AO over an endless ground, which blocks the sky below the horizon and reflects the sky's light", async () => {
  // A wall standing alone and a canopy over nothing, both 2 m, over a ground reflecting half the light.
  const wall = batchOf(new PlaneGeometry(2, 2).translate(0, 1, 0), 0);
  const canopy = batchOf(new PlaneGeometry(2, 2).rotateX(Math.PI / 2).translate(4, 3, 0), 1);
  const baked = await bake([wall, canopy], { ...AO, ground: 0.5 });
  const [standing, under] = baked.batches.map((batch) => [0, 1, 2, 3].map((channel) => valueAt(baked, batch, batch.index[0], 0, channel)));
  // The wall sees the sky above the horizon, half its light, and the ground below, which reflects half of the whole
  // sky's: 0.75 in all, leaving upward. The canopy sees the ground alone, its light leaving straight up.
  expect(standing[0]).toBeCloseTo(0.75, 1);
  expect(standing[2]).toBeGreaterThan(0.3);
  expect(under[0]).toBeCloseTo(0.5, 1);
  expect(under[2]).toBeCloseTo(2 / 3, 1);
});

test("bakes the same AO with rays aimed through sky portals, wherever they are", async () => {
  /** AO's occlusion and bent direction at three of the floor's points of a room of `grey` materials, with `portals`. */
  const ao = async (portals: BakeInput["portals"], grey: number) => {
    const baked = await bake(room(), { ...AO, density: 10 }, { grey, portals });
    return [
      [0, 0],
      [1.5, -1],
      [2.7, 2.7],
    ].flatMap(([x, z]) => [0, 1, 2, 3].map((channel) => valueAtPoint(baked, baked.batches[0], x, z, 0, channel)));
  };
  const skylight = { center: [0, 3, 0], u: [1, 0, 0], v: [0, 0, 1] };
  // Over the skylight, a portal too large, and one over a wall, where no light comes in.
  const portals = [[skylight], [{ ...skylight, u: [2, 0, 0], v: [0, 0, 2] }], [{ center: [0, 1.5, -3], u: [1, 0, 0], v: [0, 1, 0] }]];
  // In a grey room, whose light comes in directly and off its surfaces.
  const plain = await ao([], 0.5);
  for (const aimed of portals) (await ao(aimed, 0.5)).forEach((value, k) => expect(Math.abs(value - plain[k])).toBeLessThan(k % 4 ? 0.05 : 0.008));
});

/** A 2 W/sr point light 1 m over the origin. */
const lamp = { name: "lamp", position: [0, 1, 0], color: [2, 2, 2], distance: 0, decay: 2, direction: [0, 0, 0], cone: [-2, -1], size: null };

test("bakes lamps into the light, direct light falling off and shadowed, and bounced", async () => {
  // A floor under the lamp, and a box between it and the floor 1.5 m to its right.
  const floor = batchOf(new PlaneGeometry(4, 4).rotateX(-Math.PI / 2), 0);
  const box = batchOf(new BoxGeometry(0.2, 0.2, 0.2).translate(0.75, 0.5, 0), 1);
  const baked = await bake([floor, box], LIGHT, { grey: 0.5, lights: [lamp] });
  const { batches } = baked;
  expect(baked).toMatchObject({ light: true, ao: false });
  // The lamplight's red.
  const lit = (x: number, z: number) => valueAtPoint(baked, batches[0], x, z, 0, 0);
  // Straight under the light 2 W/sr at 1 m; 1.5 m to its left, at √3.25 m and slanting, about 0.34.
  expect(lit(0, 0)).toBeCloseTo(2, 0);
  expect(Math.abs(lit(-1.5, 0) - 0.34)).toBeLessThan(0.02);
  // In the box's shadow, only what the box's sides bounce.
  expect(lit(1.5, 0)).toBeLessThan(0.02);
});

test("bakes what glows as area lights where asked, lighting what faces it", async () => {
  // A 2×2 m panel glowing downward with a radiance of 1, half a metre over the middle of a 4×4 m floor.
  const floor = batchOf(new PlaneGeometry(4, 4).rotateX(-Math.PI / 2), 0);
  const panel = batchOf(new PlaneGeometry(2, 2).rotateX(Math.PI / 2).translate(0, 0.5, 0), 1);
  const emission: [number, number, number][] = [
    [0, 0, 0],
    [1, 1, 1],
    [0, 0, 0],
  ];
  // Not asked, it glows but bakes nothing.
  expect(
    await bakeWith(
      { batches: [floor, panel], coverage: [null, null], albedo: emission.map(() => [0, 0, 0]), emission, lights: [], portals: [] },
      device,
      LIGHT,
    ),
  ).toBeNull();
  const baked = await bake([floor, panel], { ...LIGHT, emissive: true }, { emission });
  const { batches } = baked;
  expect(baked).toMatchObject({ light: true, ao: false });
  const lit = (x: number, z: number) => valueAtPoint(baked, batches[0], x, z, 0, 0);
  // Under its middle π times the radiance times the share of the hemisphere's cosine-weighted view it fills, 0.83.
  expect(Math.abs(lit(0, 0) - Math.PI * 0.83)).toBeLessThan(0.15);
  // Far less at the floor's corner, which sees it low and slanting.
  expect(lit(1.9, 1.9)).toBeLessThan(lit(0, 0) / 3);
});

test("fails on a lamp that opaque surfaces enclose, not on one in an open shade or under glass", async () => {
  const floor = batchOf(new PlaneGeometry(4, 4).rotateX(-Math.PI / 2), 0);
  // A bulb's sphere around the lamp, single-sided, its inside a solid's, or double-sided.
  const bulb = new SphereGeometry(0.05, 16, 8).translate(0, 1, 0);
  for (const side of [FrontSide, DoubleSide])
    await expect(bake([floor, batchOf(bulb, 1, false, side)], LIGHT, { lights: [lamp] })).rejects.toThrow(/lamp "lamp" is enclosed by opaque surfaces/);
  // An open shade around it, and a glass globe.
  const shade = batchOf(new CylinderGeometry(0.1, 0.2, 0.2, 16, 1, true).translate(0, 1, 0), 1, false, DoubleSide);
  const baked = await bake([floor, shade, batchOf(bulb, 2, true)], LIGHT, { lights: [lamp] });
  const { batches } = baked;
  expect(valueAtPoint(baked, batches[0], 0, 0)).toBeCloseTo(2, 0);
});

test("fails on more coincident occluders than the BVH holds in one place", async () => {
  // 70000 copies of a small square's two triangles, over a floor that keeps them whole.
  const floor = batchOf(new PlaneGeometry(4, 4).rotateX(-Math.PI / 2), 0);
  const square = batchOf(new PlaneGeometry(0.1, 0.1).translate(0, 0.5, 0), 1);
  square.index = Uint32Array.from({ length: 35000 * 6 }, (_, i) => square.index[i % 6]);
  await expect(bake([floor, square])).rejects.toThrow(/crowd one spot too densely for the bake's BVH/);
});

test("fails on more occluders than the device's buffers hold", async () => {
  // As many copies of a small square's triangles as the buffers hold, and a floor's beyond them.
  const floor = batchOf(new PlaneGeometry(4, 4).rotateX(-Math.PI / 2), 0);
  const square = batchOf(new PlaneGeometry(0.1, 0.1).translate(0, 0.5, 0), 1);
  const most = device.limits.maxStorageBufferBindingSize / 64;
  square.index = Uint32Array.from({ length: 3 * most }, (_, i) => square.index[i % 6]);
  await expect(bake([floor, square])).rejects.toThrow(`this GPU's buffers hold at most ${most}`);
});
