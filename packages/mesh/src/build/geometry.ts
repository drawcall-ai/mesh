import { BackSide, DoubleSide, Matrix3, Vector3 } from "three/webgpu";
import type { BatchData, BatchMaterial } from "../merged.js";
import type { Part } from "./parts.js";

/** A batch's geometry as it grows, part by part. */
export class BatchBuilder {
  private readonly position: number[] = [];
  private readonly normal: number[] = [];
  private readonly uv: number[] = [];
  private readonly color: number[] = [];
  private readonly materialId: number[] = [];
  private readonly index: number[] = [];
  private textured = false;
  private colored = false;

  /** Whether the batch draws with the table, whose vertices carry material IDs. */
  private readonly table: boolean;

  constructor(private readonly material: BatchMaterial) {
    this.table = "state" in material;
  }

  /**
   * Add `part` in world space. In the table, which draws front faces only, a back-sided part is added turned around and
   * a double-sided one both ways, back faces first as three draws them, each side lit from its own normal.
   */
  add(part: Part, options: { id: (side: 1 | -1) => number; side: number; colors: boolean }): void {
    const sides: (1 | -1)[] = !this.table ? [1] : options.side === BackSide ? [-1] : options.side === DoubleSide ? [-1, 1] : [1];
    for (const side of sides) this.append(part, options.id(side), side, options.colors);
  }

  /** The batch's arrays; `textured` gives a table batch's every vertex a uv, as a table whose materials have textures samples them. */
  build(textured: boolean): BatchData {
    return {
      material: this.material,
      position: new Float32Array(this.position),
      normal: new Float32Array(this.normal),
      uv: this.textured || (textured && this.table) ? new Float32Array(this.uv) : null,
      color: this.colored ? new Float32Array(this.color) : null,
      materialId: this.table ? new Uint16Array(this.materialId) : null,
      index: new Uint32Array(this.index),
    };
  }

  private append(part: Part, id: number, side: 1 | -1, colors: boolean): void {
    const { geometry, matrix } = part;
    const position = geometry.getAttribute("position");
    if (!geometry.getAttribute("normal")) geometry.computeVertexNormals();
    const normal = geometry.getAttribute("normal");
    const uv = geometry.getAttribute("uv");
    const color = colors ? geometry.getAttribute("color") : undefined;
    const normalMatrix = new Matrix3().getNormalMatrix(matrix);
    // A mirroring placement turns the triangles inside out; so does adding a back side.
    const flip = matrix.determinant() < 0 !== side < 0;
    const base = this.position.length / 3;
    const v = new Vector3();
    // Only the vertices the range uses, each once, in the order the range first uses them.
    const remap = new Map<number, number>();
    const vertex = (source: number): number => {
      let target = remap.get(source);
      if (target !== undefined) return target;
      target = base + remap.size;
      remap.set(source, target);
      this.position.push(...v.fromBufferAttribute(position, source).applyMatrix4(matrix).toArray());
      this.normal.push(...v.fromBufferAttribute(normal, source).applyMatrix3(normalMatrix).normalize().multiplyScalar(side).toArray());
      this.uv.push(uv ? uv.getX(source) : 0, uv ? uv.getY(source) : 0);
      // three multiplies colour and opacity by a vertex colour's four components, or by its three and 1.
      this.color.push(color?.getX(source) ?? 1, color?.getY(source) ?? 1, color?.getZ(source) ?? 1, color && color.itemSize === 4 ? color.getW(source) : 1);
      this.materialId.push(id);
      return target;
    };
    if (uv) this.textured = true;
    if (color) this.colored = true;
    const index = geometry.index;
    for (let i = part.start; i + 2 < part.start + part.count; i += 3) {
      const [a, b, c] = [i, i + 1, i + 2].map((j) => vertex(index ? index.getX(j) : j));
      this.index.push(...(flip ? [a, c, b] : [a, b, c]));
    }
  }
}
