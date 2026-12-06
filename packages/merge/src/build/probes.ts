import { BackSide, DoubleSide, Triangle, Vector3 } from "three/webgpu";
import { NO_PROBE } from "../data.ts";
import { trianglesOf, type Piece } from "./source.ts";

/**
 * How far past its box a triangle still takes a probe, as a share of the box's smallest side: the walls, floor and
 * ceiling of a room lie on its box, and its windows' frames and glass in the wall's thickness beyond it.
 */
const MARGIN = 0.25;

/**
 * `piece`'s triangles, by their first index, by the reflection probe of `boxes` they take, or `NO_PROBE`: the probe of
 * the box nearest a triangle's centre, within the box's margin. A box that holds the centre is 0 away, so that a
 * triangle between two boxes takes the nearer's, and one inside takes it whichever way it faces. One outside takes it
 * only in front of a single face of the box, not past its edges, and facing back into it, which excludes one at right
 * angles to that face or facing away; a double-sided one needs only to be in front of the face.
 */
export function trianglesByProbe(piece: Piece, boxes: number[][]): Map<number, number[]> {
  if (boxes.length === 0) return new Map([[NO_PROBE, trianglesOf(piece)]]);
  const { geometry, matrix, material } = piece;
  const position = geometry.getAttribute("position");
  const index = geometry.index;
  const margins = boxes.map((box) => MARGIN * Math.min(box[3] - box[0], box[4] - box[1], box[5] - box[2]));
  // The side shown, which a mirroring placement turns around, as merging does its triangles; both for a double-sided one.
  const facing = material.side === DoubleSide ? 0 : (material.side === BackSide ? -1 : 1) * Math.sign(matrix.determinant());
  const byProbe = new Map<number, number[]>();
  const triangle = new Triangle();
  const corners = [triangle.a, triangle.b, triangle.c];
  const centre = new Vector3();
  const normal = new Vector3();
  const outward = new Vector3();
  for (const first of trianglesOf(piece)) {
    corners.forEach((corner, k) => corner.fromBufferAttribute(position, index ? index.getX(first + k) : first + k).applyMatrix4(matrix));
    triangle.getMidpoint(centre);
    triangle.getNormal(normal).multiplyScalar(facing);
    let probe = NO_PROBE;
    let nearest = Infinity;
    boxes.forEach((box, i) => {
      // From the box's nearest point to the centre.
      for (let k = 0; k < 3; k++) outward.setComponent(k, centre.getComponent(k) - Math.min(Math.max(centre.getComponent(k), box[k]), box[k + 3]));
      const away = outward.length();
      if (away > margins[i] || away >= nearest) return;
      const past = [0, 1, 2].filter((k) => outward.getComponent(k) !== 0).length;
      if (past > 1 || (away > 0 && facing !== 0 && normal.dot(outward) >= 0)) return;
      probe = i;
      nearest = away;
    });
    const triangles = byProbe.get(probe);
    if (triangles) triangles.push(first);
    else byProbe.set(probe, [first]);
  }
  return byProbe;
}
