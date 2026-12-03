import { Vector3 } from "three/webgpu";
import { NO_PROBE } from "../data.ts";
import { trianglesOf, type Part } from "./parts.ts";

/**
 * How far past its box a triangle still takes a probe, as a share of the box's smallest side: the walls, floor and
 * ceiling of a room lie on its box, and its windows' frames and glass in the wall's thickness beyond it.
 */
const MARGIN = 0.25;

/**
 * `part`'s triangles, by their first index, by the reflection probe of `boxes` they take, or `NO_PROBE`: the probe of
 * the box nearest a triangle's centre, within the box's margin; a box that holds it is 0 away, so that a window between
 * two rooms takes the nearer's.
 */
export function trianglesByProbe(part: Part, boxes: number[][]): Map<number, number[]> {
  if (boxes.length === 0) return new Map([[NO_PROBE, trianglesOf(part)]]);
  const { geometry, matrix } = part;
  const position = geometry.getAttribute("position");
  const index = geometry.index;
  const margins = boxes.map((box) => MARGIN * Math.min(box[3] - box[0], box[4] - box[1], box[5] - box[2]));
  const byProbe = new Map<number, number[]>();
  const corner = new Vector3();
  const centre = new Vector3();
  for (const first of trianglesOf(part)) {
    centre.set(0, 0, 0);
    for (let k = 0; k < 3; k++) centre.add(corner.fromBufferAttribute(position, index ? index.getX(first + k) : first + k));
    centre.divideScalar(3).applyMatrix4(matrix);
    let probe = NO_PROBE;
    let nearest = Infinity;
    boxes.forEach((box, i) => {
      let squared = 0;
      for (let k = 0; k < 3; k++) {
        const out = Math.max(box[k] - centre.getComponent(k), centre.getComponent(k) - box[k + 3], 0);
        squared += out * out;
      }
      const away = Math.sqrt(squared);
      if (away > margins[i] || away >= nearest) return;
      probe = i;
      nearest = away;
    });
    const triangles = byProbe.get(probe);
    if (triangles) triangles.push(first);
    else byProbe.set(probe, [first]);
  }
  return byProbe;
}
