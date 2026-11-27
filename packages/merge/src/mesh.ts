import {
  BufferAttribute,
  BufferGeometry,
  CompressedTexture,
  Group,
  MaterialLoader,
  Mesh,
  NoColorSpace,
  RGBA_ASTC_4x4_Format,
  RGBA_BPTC_Format,
  SRGBColorSpace,
} from "three/webgpu";
import { MaterialTable, MergedMaterial } from "./material.ts";
import type { BatchData, BlockFormat, MergedData, TextureData } from "./data.ts";

/** The name and `userData` a source material had, by material ID. */
export interface MaterialInfo {
  name: string;
  userData: Record<string, unknown>;
}

/**
 * A merged mesh: a group of a mesh per batch, each one draw. Table batches draw with a `MergedMaterial`, which reads
 * each vertex's material from the table by its `materialId`.
 */
export class MergedMesh extends Group {
  /**
   * The source materials of the table, by material ID: one row per material and the shadow flags of the meshes that
   * used it, and another for the back faces of a normal-mapped one without tangents, so a material can appear more than
   * once.
   */
  readonly materials: MaterialInfo[];
  private readonly table: MaterialTable;

  /** Made by `CachedMeshLoader`. */
  constructor(merged: MergedData) {
    super();
    this.table = new MaterialTable(
      merged.materials,
      merged.textures.map((texture) => textureOf(merged.format, texture)),
    );
    this.materials = merged.materials.map(({ name, userData }) => ({ name, userData }));
    const loader = new MaterialLoader();
    for (const batch of merged.batches) {
      const { material } = batch;
      if ("state" in material) {
        const mesh = new Mesh(geometryOf(batch), new MergedMaterial(this.table, material.state, batch.color !== null, batch.ao !== null));
        // The draw casts and receives where any of its materials does; the material table does the rest per material.
        const ids = new Set(batch.materialId);
        mesh.castShadow = merged.materials.some((m, id) => ids.has(id) && m.castShadow);
        mesh.receiveShadow = merged.materials.some((m, id) => ids.has(id) && m.receiveShadow);
        this.add(mesh);
      } else {
        const mesh = new Mesh(geometryOf(batch), loader.parse(material.kept));
        mesh.castShadow = material.castShadow;
        mesh.receiveShadow = material.receiveShadow;
        this.add(mesh);
      }
    }
  }

  /** A merged mesh cannot be copied: load it again for another. */
  override clone(): this {
    throw new Error("@drawcall/mesh: a merged mesh cannot be cloned; load it again, or add the same one");
  }

  /** Free the meshes' geometries and materials and the table's textures. */
  dispose(): void {
    for (const child of this.children)
      if (child instanceof Mesh) {
        child.geometry.dispose();
        child.material.dispose();
      }
    this.table.dispose();
  }
}

function geometryOf(batch: BatchData): BufferGeometry {
  const geometry = new BufferGeometry()
    .setAttribute("position", new BufferAttribute(batch.position, 3))
    .setAttribute("normal", new BufferAttribute(batch.normal, 3))
    .setIndex(new BufferAttribute(batch.index, 1));
  if (batch.tangent) geometry.setAttribute("tangent", new BufferAttribute(batch.tangent, 4));
  if (batch.uv) geometry.setAttribute("uv", new BufferAttribute(batch.uv, 2));
  if (batch.color) geometry.setAttribute("color", new BufferAttribute(batch.color, 4, true));
  if (batch.materialId) geometry.setAttribute("materialId", new BufferAttribute(batch.materialId, 1));
  // A WebGPU vertex buffer strides in whole multiples of 4 bytes, so a byte per vertex goes up as a float.
  if (batch.ao)
    geometry.setAttribute(
      "ao",
      new BufferAttribute(
        Float32Array.from(batch.ao, (v) => v / 255),
        1,
      ),
    );
  geometry.computeBoundingSphere();
  return geometry;
}

function textureOf(format: BlockFormat, { name, srgb, size, sampler, levels }: TextureData): CompressedTexture {
  const mipmaps = levels.map((data, level) => ({ data, width: Math.max(1, size >> level), height: Math.max(1, size >> level) }));
  const texture = new CompressedTexture(mipmaps, size, size, format === "bc7" ? RGBA_BPTC_Format : RGBA_ASTC_4x4_Format);
  texture.name = name;
  texture.colorSpace = srgb ? SRGBColorSpace : NoColorSpace;
  Object.assign(texture, sampler);
  texture.needsUpdate = true;
  return texture;
}
