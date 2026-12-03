import { ExtrudeGeometry, InstancedMesh, Matrix4, Shape, Vector2, type BufferGeometry, type Material } from "three/webgpu";
import { box, merge } from "@drawcall/mesh-example-suburban-house/geometry.ts";

/** A bay's length, from post to post, and the height of its posts. */
const BAY = 2.4;
const HEIGHT = 1;

/**
 * A painted picket fence of `bays` bays along +x from the origin, one instance per bay: a post, two rails behind the
 * pickets, and pointed pickets with bevelled edges.
 */
export function picketFence(material: Material, bays: number): InstancedMesh {
  const fence = new InstancedMesh(bayGeometry(), material, bays);
  for (let i = 0; i < bays; i++) fence.setMatrixAt(i, new Matrix4().makeTranslation(i * BAY, 0, 0));
  fence.name = "picket fence";
  fence.castShadow = fence.receiveShadow = true;
  return fence;
}

function bayGeometry(): BufferGeometry {
  const parts: BufferGeometry[] = [box(0.09, HEIGHT + 0.12, 0.09).translate(0, (HEIGHT + 0.12) / 2, 0)];
  for (const y of [0.22, HEIGHT - 0.2]) parts.push(box(BAY, 0.085, 0.035).translate(BAY / 2, y, 0.0625));
  const [width, gap] = [0.085, 0.06];
  const outline = new Shape([
    new Vector2(-width / 2, 0),
    new Vector2(width / 2, 0),
    new Vector2(width / 2, 0.9),
    new Vector2(0, 0.96),
    new Vector2(-width / 2, 0.9),
  ]);
  for (let x = 0.045 + width / 2; x < BAY - 0.045 - width / 2; x += width + gap) {
    const picket = new ExtrudeGeometry(outline, { depth: 0.02, bevelEnabled: true, bevelThickness: 0.003, bevelSize: 0.003, bevelSegments: 1 });
    parts.push(picket.translate(x, 0.05, 0.083));
  }
  return merge(parts);
}
