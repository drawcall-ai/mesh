import { BackSide, FrontSide, Matrix3, Vector3 } from "three/webgpu";
import type { BatchData, BatchMaterial } from "../data.js";
import type { Part } from "./parts.js";

/** A batch's geometry as it grows, part by part. */
export class BatchBuilder {
  private readonly position: number[] = [];
  private readonly normal: number[] = [];
  private readonly tangent: number[] = [];
  private readonly uv: number[] = [];
  private readonly color: number[] = [];
  private readonly materialId: number[] = [];
  private readonly index: number[] = [];
  private textured = false;
  private colored = false;

  /** Whether the batch draws with the table, whose vertices carry material IDs. */
  private readonly table: boolean;

  constructor(
    private readonly material: BatchMaterial,
    /** Whether its parts have tangents, which it keeps. */
    private readonly tangents: boolean,
  ) {
    this.table = "state" in material;
  }

  /**
   * Add `part` in world space. In the table, which draws front faces only, a back-sided part is added turned around and
   * a double-sided one both ways, back faces first as three draws them, each side lit from its own normal.
   */
  add(part: Part, options: { id: (side: 1 | -1) => number; side: number; colors: boolean }): void {
    for (const side of this.sidesOf(options.side)) this.append(part, options.id(side), side, options.colors);
  }

  /** The sides to add of a part of material `side`: a kept material draws its sides itself. */
  private sidesOf(side: number): (1 | -1)[] {
    if (!this.table || side === FrontSide) return [1];
    return side === BackSide ? [-1] : [-1, 1];
  }

  /** The batch's arrays; where the table `samples` textures, every vertex of a table batch has a uv. */
  build(samples: boolean): BatchData {
    return {
      material: this.material,
      position: new Float32Array(this.position),
      normal: new Float32Array(this.normal),
      tangent: this.tangents ? new Float32Array(this.tangent) : null,
      uv: this.textured || (samples && this.table) ? new Float32Array(this.uv) : null,
      color: this.colored ? new Float32Array(this.color) : null,
      materialId: this.table ? new Uint16Array(this.materialId) : null,
      index: new Uint32Array(this.index),
    };
  }

  private append(part: Part, id: number, side: 1 | -1, colors: boolean): void {
    const { geometry, matrix } = part;
    const position = geometry.getAttribute("position");
    const normal = geometry.getAttribute("normal");
    if (!normal) throw new Error(`@drawcall/mesh: "${part.name}" has no normals, which three lights as facing up; give it normals`);
    const uv = geometry.getAttribute("uv");
    const color = colors ? geometry.getAttribute("color") : undefined;
    const tangent = this.tangents ? geometry.getAttribute("tangent") : undefined;
    const normalMatrix = new Matrix3().getNormalMatrix(matrix);
    const linear = new Matrix3().setFromMatrix4(matrix);
    // three takes the bitangent as normal × tangent times the tangent's w, which a mirroring placement turns around. On
    // a back face it turns tangent and bitangent around with the normal, as a back side added turned around has them.
    const handedness = (matrix.determinant() < 0 ? -1 : 1) * side;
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
      if (tangent)
        this.tangent.push(
          ...v.fromBufferAttribute(tangent, source).applyMatrix3(linear).normalize().multiplyScalar(side).toArray(),
          tangent.getW(source) * handedness,
        );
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
