import { BufferGeometry, Float32BufferAttribute, Matrix4, MeshStandardMaterial } from "three/webgpu";
import { expect, test } from "vitest";
import { NO_PROBE } from "../src/data.ts";
import type { Piece } from "../src/build/source.ts";
import { trianglesByProbe } from "../src/build/probes.ts";

/** A piece of one triangle per corner list, front faces wound counter-clockwise. */
function piece(...triangles: number[][]): Piece {
  const geometry = new BufferGeometry().setAttribute("position", new Float32BufferAttribute(triangles.flat(), 3));
  return {
    name: "piece",
    geometry,
    start: 0,
    count: triangles.length * 3,
    matrix: new Matrix4(),
    material: new MeshStandardMaterial(),
    castShadow: true,
    receiveShadow: true,
  };
}

test("gives a triangle just past a room's box the room's probe only in front of one of its faces, facing back into it", () => {
  // A room 0..2 on each axis, its wall's outside 0.1 past it at z = 2.1.
  const room = [0, 0, 0, 2, 2, 2];
  const taken = trianglesByProbe(
    piece(
      // inside the box, facing out: the room's wall
      [0.5, 0.5, 1.9, 1.5, 0.5, 1.9, 1, 1.5, 1.9],
      // past it, facing the room: a window frame's inner side
      [0.5, 0.5, 2.05, 1, 1.5, 2.05, 1.5, 0.5, 2.05],
      // past it, facing away: the wall's outside
      [0.5, 0.5, 2.1, 1.5, 0.5, 2.1, 1, 1.5, 2.1],
      // past it, facing up, along the wall: a ledge outside
      [0.5, 1, 2.1, 1, 1, 2.3, 1.5, 1, 2.1],
      // past its bottom edge, facing up into it: gravel at the wall's foot
      [0.5, -0.1, 2.1, 1, -0.1, 2.3, 1.5, -0.1, 2.1],
    ),
    [room],
  );
  expect(taken.get(0)).toEqual([0, 3]);
  expect(taken.get(NO_PROBE)).toEqual([6, 9, 12]);
});
