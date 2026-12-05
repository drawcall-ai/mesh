import { Matrix3, Vector3 } from "three/webgpu";
import { NO_PROBE, type BatchData, type BatchMaterial } from "../data.ts";
import type { Piece } from "./source.ts";

/** A batch's geometry as it grows, piece by piece. */
export class BatchBuilder {
  private readonly position: number[] = [];
  private readonly normal: number[] = [];
  private readonly tangent: number[] = [];
  private readonly uv: number[] = [];
  private readonly color: number[] = [];
  private readonly materialId: number[] = [];
  private readonly probe: number[] = [];
  private readonly index: number[] = [];
  private colored = false;

  /** Whether the batch draws with the table, whose vertices carry material IDs. */
  private readonly table: boolean;

  constructor(
    /** The part of the source it draws. */
    private readonly part: number,
    private readonly material: BatchMaterial,
    /** Whether its pieces have tangents, which it keeps. */
    private readonly tangents: boolean,
  ) {
    this.table = "state" in material;
  }

  /** The batch's arrays; every vertex of a table batch whose materials have textures has a uv, which only they read. */
  build(): BatchData {
    const textured = "state" in this.material && Number(this.material.state.maps) > 0;
    return {
      part: this.part,
      material: this.material,
      position: new Float32Array(this.position),
      normal: new Float32Array(this.normal),
      tangent: this.tangents ? new Float32Array(this.tangent) : null,
      uv: textured ? new Float32Array(this.uv) : null,
      color: this.colored ? Uint8Array.from(this.color, (v) => Math.round(v * 255)) : null,
      materialId: this.table ? new Uint16Array(this.materialId) : null,
      probe: this.probe.some((probe) => probe !== NO_PROBE) ? new Uint16Array(this.probe) : null,
      bakedUv: null,
      bakedBackUv: null,
      baked: null,
      bakedBack: null,
      index: new Uint32Array(this.index),
      origin: [0, 0, 0],
    };
  }

  /**
   * Add `piece`'s `triangles`, by their first index, in world space, their vertices of material `id` and, in a table
   * batch, of reflection probe `probe`, if any.
   */
  add(piece: Piece, id: number, triangles: number[], probe = NO_PROBE): void {
    const { geometry, matrix } = piece;
    const position = geometry.getAttribute("position");
    // Unlit materials read no normals; lit ones without them three lights as facing up, which merging would not keep.
    const normal = geometry.getAttribute("normal");
    if (!normal && !("isMeshBasicMaterial" in piece.material)) throw new Error(`@drawcall/mesh: "${piece.name}" is lit but has no normals; give it normals`);
    const uv = geometry.getAttribute("uv");
    const color = piece.material.vertexColors ? geometry.getAttribute("color") : undefined;
    const tangent = this.tangents ? geometry.getAttribute("tangent") : undefined;
    const normalMatrix = new Matrix3().getNormalMatrix(matrix);
    const linear = new Matrix3().setFromMatrix4(matrix);
    // A mirroring placement turns the triangles inside out.
    const flip = matrix.determinant() < 0;
    const base = this.position.length / 3;
    const v = new Vector3();
    // Only the vertices the triangles use, each once, in the order they first use them: vertices of their own, so that
    // triangles of different probes share none.
    const remap = new Map<number, number>();
    const vertex = (source: number): number => {
      let target = remap.get(source);
      if (target !== undefined) return target;
      target = base + remap.size;
      remap.set(source, target);
      this.position.push(...v.fromBufferAttribute(position, source).applyMatrix4(matrix).toArray());
      this.normal.push(...(normal ? v.fromBufferAttribute(normal, source).applyMatrix3(normalMatrix).normalize().toArray() : [0, 0, 1]));
      // three takes the bitangent as normal × tangent times the tangent's w, which turns with a mirroring placement as
      // the source's does.
      if (tangent) this.tangent.push(...v.fromBufferAttribute(tangent, source).applyMatrix3(linear).normalize().toArray(), tangent.getW(source));
      // Only the table samples textures and reads material IDs.
      if (this.table) {
        this.uv.push(uv ? uv.getX(source) : 0, uv ? uv.getY(source) : 0);
        this.materialId.push(id);
        this.probe.push(probe);
      }
      // three multiplies colour and opacity by a vertex colour's four components, or by its three and 1.
      const rgba = [color?.getX(source) ?? 1, color?.getY(source) ?? 1, color?.getZ(source) ?? 1, color && color.itemSize === 4 ? color.getW(source) : 1];
      if (rgba.some((v) => !(v >= 0 && v <= 1))) throw new Error(`@drawcall/mesh: "${piece.name}" has vertex colours outside 0 to 1, which do not merge`);
      this.color.push(...rgba);
      return target;
    };
    if (color) this.colored = true;
    const index = geometry.index;
    for (const i of triangles) {
      const [a, b, c] = [i, i + 1, i + 2].map((j) => vertex(index ? index.getX(j) : j));
      this.index.push(...(flip ? [a, c, b] : [a, b, c]));
    }
  }
}
