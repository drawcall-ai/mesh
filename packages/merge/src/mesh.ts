import { attribute, float, mix, uniform } from "three/tsl";
import {
  BufferAttribute,
  BufferGeometry,
  CompressedTexture,
  Group,
  LessEqualDepth,
  MaterialLoader,
  Mesh,
  MeshBasicNodeMaterial,
  NoColorSpace,
  RED_RGTC1_Format,
  RGBA_ASTC_4x4_Format,
  RGBA_BPTC_Format,
  SRGBColorSpace,
  type Node,
  type UniformNode,
} from "three/webgpu";
import { MaterialTable, MergedMaterial } from "./material.ts";
import type { BatchData, BlockFormat, MergedData, TextureData } from "./data.ts";

/** The name and `userData` a source material had, by material ID. */
export interface MaterialInfo {
  name: string;
  userData: Record<string, unknown>;
}

/**
 * A merged mesh: a group of a mesh per batch, each one draw, and after each opaque table batch the depth-only draw of
 * it that `prepass` makes, which draws first. Table batches draw with a `MergedMaterial`, which reads each vertex's material from the
 * table by its `materialId`.
 */
export class MergedMesh extends Group {
  /**
   * The source materials of the table, by material ID: one row per material and the shadow flags of the meshes that
   * used it, and another for the back faces of a normal-mapped one without tangents, so a material can appear more than
   * once.
   */
  readonly materials: MaterialInfo[];
  /** The ambient occlusion of the table's surfaces, from 0 (occluded) to 1, where the mesh was loaded with AO. */
  readonly occlusion: Node<"float"> | null;
  /** How much of `occlusion` the materials apply, from 0 (none) to 1 (all, the default). */
  readonly aoIntensity: UniformNode<"float"> = uniform(1);
  private readonly table: MaterialTable;

  /** Made by `CachedMeshLoader`. */
  constructor(merged: MergedData) {
    super();
    this.table = new MaterialTable(
      merged.materials,
      merged.textures.map((texture) => textureOf(merged.format, texture)),
    );
    this.materials = merged.materials.map(({ name, userData }) => ({ name, userData }));
    this.occlusion = merged.aoMap === null ? null : this.table.sample(merged.aoMap, attribute<"vec2">("aoUv", "vec2")).x;
    const applied = this.occlusion && mix(float(1), this.occlusion, this.aoIntensity);
    const loader = new MaterialLoader();
    for (const batch of merged.batches) {
      const { material } = batch;
      if ("state" in material) {
        const mesh = new Mesh(geometryOf(batch), new MergedMaterial(this.table, material.state, batch.color !== null, batch.aoUv && applied));
        // The draw casts and receives where any of its materials does; the material table does the rest per material.
        const ids = new Set(batch.materialId);
        mesh.castShadow = merged.materials.some((m, id) => ids.has(id) && m.castShadow);
        mesh.receiveShadow = merged.materials.some((m, id) => ids.has(id) && m.receiveShadow);
        this.add(mesh);
        if (prepassed(material.state)) this.add(prepass(mesh.geometry, material.state));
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

/**
 * Whether a table batch of `state` draws its depth first: an opaque one that writes depth and tests it as three does by
 * default, and tests no alpha, which a depth-only draw would not cut out.
 */
function prepassed(state: Record<string, number | boolean>): boolean {
  return !state.transparent && !state.alphaTested && state.depthTest !== false && state.depthWrite !== false && state.depthFunc === LessEqualDepth;
}

/**
 * A depth-only draw of a table batch's `geometry` before every opaque draw. One draw has no order three can sort front
 * to back, and shades every fragment that passes the depth drawn so far: with the depth drawn first, it shades each
 * pixel once.
 */
function prepass(geometry: BufferGeometry, { polygonOffset, polygonOffsetFactor, polygonOffsetUnits }: Record<string, number | boolean>): Mesh {
  const material = new MeshBasicNodeMaterial({ colorWrite: false });
  material.polygonOffset = polygonOffset === true;
  material.polygonOffsetFactor = Number(polygonOffsetFactor);
  material.polygonOffsetUnits = Number(polygonOffsetUnits);
  const depth = new Mesh(geometry, material);
  depth.renderOrder = -1;
  depth.raycast = () => {};
  return depth;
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
  if (batch.aoUv) geometry.setAttribute("aoUv", new BufferAttribute(batch.aoUv, 2, true));
  geometry.computeBoundingSphere();
  return geometry;
}

function textureOf(format: BlockFormat, { name, srgb, width, height, channels, sampler, levels }: TextureData): CompressedTexture {
  const mipmaps = levels.map((data, level) => ({ data, width: Math.max(1, width >> level), height: Math.max(1, height >> level) }));
  const blocks = format === "astc" ? RGBA_ASTC_4x4_Format : channels === 1 ? RED_RGTC1_Format : RGBA_BPTC_Format;
  const texture = new CompressedTexture(mipmaps, width, height, blocks);
  texture.name = name;
  texture.colorSpace = srgb ? SRGBColorSpace : NoColorSpace;
  Object.assign(texture, sampler);
  texture.needsUpdate = true;
  return texture;
}
