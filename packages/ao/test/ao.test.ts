import { bakeAO, resolveAO } from "@drawcall/ao";
import type { BatchData } from "@drawcall/merge";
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
    ao: null,
    index: Uint32Array.from(geometry.index?.array ?? []),
  };
}

/** A 4 m floor of two triangles, a box standing on it, and a pane of glass over it. */
const floor = batchOf(new PlaneGeometry(4, 4).rotateX(-Math.PI / 2), 0);
const box = batchOf(new BoxGeometry(0.4, 0.4, 0.4).translate(0, 0.2, 0), 1);
const glass = batchOf(new PlaneGeometry(1, 1).translate(0, 0.5, 0), 2, true);
const adapter = await navigator.gpu.requestAdapter();
if (!adapter) throw new Error("no WebGPU adapter");
const device = await adapter.requestDevice();
const [ground, , pane] = await bakeAO([floor, box, glass], device, resolveAO({}));

const points = (batch: BatchData) =>
  Array.from({ length: batch.position.length / 3 }, (_, v) => ({
    x: batch.position[3 * v],
    z: batch.position[3 * v + 2],
    ao: (batch.ao?.[v] ?? NaN) / 255,
    v,
  }));

test("darkens a surface where an occluder stands on it, refining it there", () => {
  const near = points(ground).filter(({ x, z }) => Math.max(Math.abs(x), Math.abs(z)) < 0.35);
  const far = points(ground).filter(({ x, z }) => Math.max(Math.abs(x), Math.abs(z)) > 1.5);
  expect(Math.min(...near.map(({ ao }) => ao))).toBeLessThan(0.75);
  expect(Math.min(...far.map(({ ao }) => ao))).toBeGreaterThan(0.95);
  // Vertices per square metre near the box, of 0.49 m², and in the ring far from it, of 7 m².
  expect(near.length / 0.49).toBeGreaterThan((5 * far.length) / 7);
});

test("keeps what the surface drew: its arrays interpolated along its edges, its material, and transparent batches as they were", () => {
  // The floor's uv runs linearly with position, so every vertex added keeps it exactly.
  for (const { x, z, v } of points(ground)) {
    expect(ground.uv?.[2 * v]).toBeCloseTo((x + 2) / 4, 5);
    expect(ground.uv?.[2 * v + 1]).toBeCloseTo((2 - z) / 4, 5);
  }
  expect(new Set(ground.materialId)).toEqual(new Set([0]));
  expect(pane).toBe(glass);
});

test("gives the faces of a solid sunk into another, where they are hidden, the AO of their visible part", async () => {
  // A post sunk into a slab: its sides' vertices inside the slab are hidden, and would darken the sides above it.
  const slab = batchOf(new BoxGeometry(4, 0.2, 4).translate(0, -0.1, 0), 0);
  const post = batchOf(new BoxGeometry(0.2, 2, 0.2).translate(0, 0.9, 0), 1);
  const [, sunk] = await bakeAO([slab, post], device, resolveAO({}));
  const sides = Array.from({ length: sunk.position.length / 3 }, (_, v) => ({
    y: sunk.position[3 * v + 1],
    up: sunk.normal[3 * v + 1],
    ao: (sunk.ao?.[v] ?? NaN) / 255,
  }));
  const hidden = sides.filter(({ y, up }) => up === 0 && y < -0.1);
  expect(hidden.length).toBeGreaterThan(0);
  expect(Math.min(...hidden.map(({ ao }) => ao))).toBeGreaterThan(0.5);
});
