import { BackSide, FrontSide, Matrix3, Vector3 } from "three/webgpu";
import type { BatchData, BatchMaterial } from "../data.ts";
import type { Part } from "./parts.ts";

/** A batch's geometry as it grows, part by part. */
export class BatchBuilder {
  private readonly position: number[] = [];
  private readonly normal: number[] = [];
  private readonly tangent: number[] = [];
  private readonly uv: number[] = [];
  private readonly color: number[] = [];
  private readonly materialId: number[] = [];
  private readonly index: number[] = [];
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
  add(part: Part, id: (facing: 1 | -1) => number): void {
    for (const facing of this.facingsOf(part.material.side)) this.append(part, id(facing), facing);
  }

  /** Which way round to add a part of material `side`, front as it is or back turned around; a kept material draws its sides itself. */
  private facingsOf(side: number): (1 | -1)[] {
    if (!this.table || side === FrontSide) return [1];
    return side === BackSide ? [-1] : [-1, 1];
  }

  /** The batch's arrays; where the table has textures, every vertex of a table batch has a uv, which only they read. */
  build(tableTextured: boolean): BatchData {
    return {
      material: this.material,
      position: new Float32Array(this.position),
      normal: new Float32Array(this.normal),
      tangent: this.tangents ? new Float32Array(this.tangent) : null,
      uv: tableTextured && this.table ? new Float32Array(this.uv) : null,
      color: this.colored ? Uint16Array.from(this.color, (v) => Math.round(v * 65535)) : null,
      materialId: this.table ? new Uint16Array(this.materialId) : null,
      aoUv: null,
      index: new Uint32Array(this.index),
    };
  }

  private append(part: Part, id: number, facing: 1 | -1): void {
    const { geometry, matrix } = part;
    const position = geometry.getAttribute("position");
    // Unlit materials read no normals; lit ones without them three lights as facing up, which merging would not keep.
    const normal = geometry.getAttribute("normal");
    if (!normal && !("isMeshBasicMaterial" in part.material)) throw new Error(`@drawcall/mesh: "${part.name}" is lit but has no normals; give it normals`);
    const uv = geometry.getAttribute("uv");
    const color = part.material.vertexColors ? geometry.getAttribute("color") : undefined;
    const tangent = this.tangents ? geometry.getAttribute("tangent") : undefined;
    const normalMatrix = new Matrix3().getNormalMatrix(matrix);
    const linear = new Matrix3().setFromMatrix4(matrix);
    // A mirroring placement turns the triangles inside out; so does adding a back side.
    const flip = matrix.determinant() < 0 !== facing < 0;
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
      this.normal.push(...(normal ? v.fromBufferAttribute(normal, source).applyMatrix3(normalMatrix).normalize().multiplyScalar(facing).toArray() : [0, 0, 1]));
      // three takes the bitangent as normal × tangent times the tangent's w, which turns with a mirroring placement as
      // the source's does. On a back face it turns tangent and bitangent around with the normal, as a back side added
      // turned around has them.
      if (tangent)
        this.tangent.push(
          ...v.fromBufferAttribute(tangent, source).applyMatrix3(linear).normalize().multiplyScalar(facing).toArray(),
          tangent.getW(source) * facing,
        );
      // Only the table samples textures and reads material IDs.
      if (this.table) {
        this.uv.push(uv ? uv.getX(source) : 0, uv ? uv.getY(source) : 0);
        this.materialId.push(id);
      }
      // three multiplies colour and opacity by a vertex colour's four components, or by its three and 1.
      const rgba = [color?.getX(source) ?? 1, color?.getY(source) ?? 1, color?.getZ(source) ?? 1, color && color.itemSize === 4 ? color.getW(source) : 1];
      if (rgba.some((v) => !(v >= 0 && v <= 1))) throw new Error(`@drawcall/mesh: "${part.name}" has vertex colours outside 0 to 1, which do not merge`);
      this.color.push(...rgba);
      return target;
    };
    if (color) this.colored = true;
    const index = geometry.index;
    for (let i = part.start; i + 2 < part.start + part.count; i += 3) {
      const [a, b, c] = [i, i + 1, i + 2].map((j) => vertex(index ? index.getX(j) : j));
      this.index.push(...(flip ? [a, c, b] : [a, b, c]));
    }
  }
}
