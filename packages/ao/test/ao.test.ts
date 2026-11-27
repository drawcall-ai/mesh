import { bakeAO } from "@drawcall/ao";
import { resolveAO } from "@drawcall/ao/options";
import type { AOMapData, BatchData } from "@drawcall/merge";
import { BoxGeometry, PlaneGeometry, type BufferGeometry } from "three";
import { expect, test } from "vitest";

/** A table batch of `geometry`, every vertex of material `id`. */
function batchOf(geometry: BufferGeometry, id: number, transparent = false): BatchData {
  const array = (name: string) => Float32Array.from(geometry.getAttribute(name).array);
  const count = geometry.getAttribute("position").count;
  return {
    material: { state: { transparent } },
    position: array("position"),
    normal: array("normal"),
    tangent: null,
    uv: array("uv"),
    color: null,
    materialId: new Uint16Array(count).fill(id),
    aoUv: null,
    index: Uint32Array.from(geometry.index?.array ?? []),
  };
}

const adapter = await navigator.gpu.requestAdapter();
if (!adapter) throw new Error("no WebGPU adapter");
const device = await adapter.requestDevice();

/** The AO map's value, from 0 to 1, at vertex `v` of `batch`. */
const aoAt = ({ width, height, texels }: AOMapData, batch: BatchData, v: number) => {
  if (!batch.aoUv) throw new Error("the batch has no place in the AO map");
  const [x, y] = [width, height].map((side, k) => Math.min(side - 1, Math.floor(((batch.aoUv?.[2 * v + k] ?? 0) / 65535) * side)));
  return texels[y * width + x] / 255;
};
const vertices = (batch: BatchData) =>
  Array.from({ length: batch.position.length / 3 }, (_, v) => ({ x: batch.position[3 * v], y: batch.position[3 * v + 1], z: batch.position[3 * v + 2], v }));

test("bakes an AO map, darker where an occluder stands, keeping every triangle and what the batches drew", async () => {
  // A 4 m floor of two triangles, a box standing on it, and a pane of glass over it.
  const floor = batchOf(new PlaneGeometry(4, 4).rotateX(-Math.PI / 2), 0);
  const box = batchOf(new BoxGeometry(0.4, 0.4, 0.4).translate(0, 0.2, 0), 1);
  const glass = batchOf(new PlaneGeometry(1, 1).translate(0, 0.5, 0), 2, true);
  const { batches, aoMap } = await bakeAO([floor, box, glass], device, resolveAO({}));
  const [ground, , pane] = batches;
  expect(ground.index.length).toBe(floor.index.length);
  expect(pane).toBe(glass);
  // Two centimetres a texel: the floor and the box cover about 18 m², which xatlas packs into a map of about 64k texels.
  expect(aoMap.width * aoMap.height).toBeLessThan(2 * 18 * 50 ** 2);
  // Along the box's foot, compared with the floor's corners.
  const { width, height, texels } = aoMap;
  const at = (x: number, z: number) => {
    // The floor's uv runs with position, so its place in the map does too: interpolate it from its corners.
    const corners = vertices(ground);
    const weights = corners.map(({ x: cx, z: cz }) => Math.max(0, 1 - Math.abs(x - cx) / 4) * Math.max(0, 1 - Math.abs(z - cz) / 4));
    const [u, v] = [0, 1].map((k) => corners.reduce((sum, { v: i }, j) => sum + (weights[j] * (ground.aoUv?.[2 * i + k] ?? 0)) / 65535, 0));
    return texels[Math.floor(v * height) * width + Math.floor(u * width)] / 255;
  };
  expect(at(0.22, 0)).toBeLessThan(0.6);
  expect(at(1.8, 1.8)).toBeGreaterThan(0.95);
  expect(Math.min(...vertices(ground).map(({ v }) => aoAt(aoMap, ground, v)))).toBeGreaterThan(0.9);
  // Every array follows the vertices xatlas split: the floor's uv still runs with position.
  for (const { x, z, v } of vertices(ground)) {
    expect(ground.uv?.[2 * v]).toBeCloseTo((x + 2) / 4, 5);
    expect(ground.uv?.[2 * v + 1]).toBeCloseTo((2 - z) / 4, 5);
  }
});

test("gives the faces of a solid sunk into another, where they are hidden, the AO of their visible part", async () => {
  // A post sunk into a slab: its sides' texels inside the slab are hidden, and would darken the sides above it.
  const slab = batchOf(new BoxGeometry(4, 0.2, 4).translate(0, -0.1, 0), 0);
  const post = batchOf(new BoxGeometry(0.2, 2, 0.2).translate(0, 0.9, 0), 1);
  const { batches, aoMap } = await bakeAO([slab, post], device, resolveAO({}));
  const sunk = batches[1];
  const hidden = vertices(sunk).filter(({ y, v }) => sunk.normal[3 * v + 1] === 0 && y < -0.05);
  expect(hidden.length).toBeGreaterThan(0);
  // Traced from inside the slab, they read about 0.
  expect(Math.min(...hidden.map(({ v }) => aoAt(aoMap, sunk, v)))).toBeGreaterThan(0.3);
});

test("gives a large surface nothing comes near almost no texels, since its AO is 1 throughout", async () => {
  const floor = batchOf(new PlaneGeometry(4, 4).rotateX(-Math.PI / 2), 0);
  const box = batchOf(new BoxGeometry(0.4, 0.4, 0.4).translate(0, 0.2, 0), 1);
  // A 40 m field far beyond the radius of anything.
  const field = batchOf(new PlaneGeometry(40, 40).rotateX(-Math.PI / 2).translate(100, 0, 0), 2);
  const alone = (await bakeAO([floor, box], device, resolveAO({}))).aoMap;
  const { batches, aoMap } = await bakeAO([floor, box, field], device, resolveAO({}));
  expect(aoMap.width * aoMap.height).toBeLessThan(1.5 * alone.width * alone.height);
  expect(Math.min(...vertices(batches[2]).map(({ v }) => aoAt(aoMap, batches[2], v)))).toBe(1);
});
