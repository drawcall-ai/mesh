import { BackSide, DoubleSide, Triangle, Vector3 } from "three/webgpu";
import { NO_PROBE, type Probes } from "../data.ts";
import { triangleOf, type Piece } from "./source.ts";

/**
 * How far past its box a triangle still takes a probe, as a share of the box's smallest side: the walls, floor and
 * ceiling of a room lie on its box, and its windows' frames and glass in the wall's thickness beyond it.
 */
const MARGIN = 0.25;

/**
 * `piece`'s `triangles`, by their first index, by the reflection probe of `probes` they take, or `NO_PROBE`: the probe of
 * the box nearest a triangle's centre, within the box's margin, where it faces the probe; a box that holds it is 0 away,
 * so that a window between two rooms takes the nearer's, and a triangle in it takes it whichever way it faces. A wall's
 * face outside, which faces away from the room's probe, takes none.
 */
export function trianglesByProbe(piece: Piece, triangles: number[], { boxes, positions }: Omit<Probes, "faces">): Map<number, number[]> {
  if (boxes.length === 0) return new Map([[NO_PROBE, triangles]]);
  const { matrix, material } = piece;
  const margins = boxes.map((box) => MARGIN * Math.min(box[3] - box[0], box[4] - box[1], box[5] - box[2]));
  // The side shown, which a mirroring placement turns around, as merging does its triangles; both for a double-sided one.
  const facing = material.side === DoubleSide ? 0 : (material.side === BackSide ? -1 : 1) * Math.sign(matrix.determinant());
  const byProbe = new Map<number, number[]>();
  const triangle = new Triangle();
  const centre = new Vector3();
  const normal = new Vector3();
  const toward = new Vector3();
  for (const first of triangles) {
    triangleOf(piece, first, triangle).getMidpoint(centre);
    triangle.getNormal(normal).multiplyScalar(facing);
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
      if (away > 0 && normal.dot(toward.fromArray(positions[i]).sub(centre)) < 0) return;
      probe = i;
      nearest = away;
    });
    const taking = byProbe.get(probe);
    if (taking) taking.push(first);
    else byProbe.set(probe, [first]);
  }
  return byProbe;
}
