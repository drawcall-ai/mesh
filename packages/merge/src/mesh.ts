import { Fn, attribute, float, frontFacing, mix, sRGBTransferEOTF, select, uniform, vec2, vec3 } from "three/tsl";
import {
  BufferAttribute,
  BufferGeometry,
  InterleavedBuffer,
  InterleavedBufferAttribute,
  CompressedTexture,
  Group,
  LessEqualDepth,
  MaterialLoader,
  Mesh,
  NoColorSpace,
  RED_RGTC1_Format,
  RGBA_ASTC_4x4_Format,
  RGBA_BPTC_Format,
  SRGBColorSpace,
  type Node,
  type UniformNode,
} from "three/webgpu";
import { DepthMaterial, MaterialTable, MergedMaterial, type Interior } from "./material.ts";
import { Reflections, type ReflectionData } from "./reflections.ts";
import { type BlockFormat, type DrawnBatch, type MergedData, type TextureData } from "./data.ts";

/** The name and `userData` a source material had, by material ID. */
export interface MaterialInfo {
  name: string;
  userData: Record<string, unknown>;
}

/**
 * A merged mesh: a group of a mesh per batch, each one draw. Table batches draw with a `MergedMaterial`, which reads
 * each vertex's material from the table by its `materialId`; an opaque one has a child that draws its depth first.
 */
export class MergedMesh extends Group {
  /**
   * The source materials of the table, by material ID: one row per material and the shadow flags of the meshes that
   * used it, so a material can appear more than once.
   */
  readonly materials: MaterialInfo[];
  /** The ambient occlusion of the table's surfaces, from 0 (occluded) to 1, where the mesh was loaded with AO. */
  readonly occlusion: Node<"float"> | null;
  /** How much of `occlusion` the materials apply, from 0 (none) to 1 (all, the default). */
  readonly aoIntensity: UniformNode<"float"> = uniform(1);
  /** How bright the baked lamps of an interior shine, 1 as baked: 0 turns them off. */
  readonly lampIntensity: UniformNode<"float"> = uniform(1);
  /** The room an interior reflects, where it was loaded with reflections: where it is captured, and `update` to capture it again. */
  readonly reflections: Reflections | null;
  private readonly table: MaterialTable;

  /** Made by `CachedMeshLoader`. */
  constructor(merged: MergedData, reflections: ReflectionData | null = null) {
    super();
    this.table = new MaterialTable(
      merged.materials,
      merged.textures.map((texture) => textureOf(merged.format, texture)),
    );
    this.materials = merged.materials.map(({ name, userData }) => ({ name, userData }));
    // Where in the map: a double-sided batch's backs have places of their own.
    const at = Fn((builder) =>
      builder.geometry.hasAttribute("bakedBackUv")
        ? select(frontFacing, attribute<"vec2">("bakedUv", "vec2"), attribute<"vec2">("bakedBackUv", "vec2"))
        : attribute<"vec2">("bakedUv", "vec2"),
    )();
    const { bakedMap, lightScale } = merged;
    const baked = bakedMap === null ? null : this.table.sample(bakedMap, at);
    // The map's AO at each fragment, its alpha beside light, times the corner AO each vertex carries above its material
    // ID, of the side drawn: the front's low byte or the back's high one, unpacked for each vertex, as integers pass to
    // fragments unblended. Both are stored on a square-root curve.
    const packed = attribute<"uint">("materialAO", "uint");
    const corners = vec2(packed.shiftRight(16).bitAnd(255).toFloat(), packed.shiftRight(24).toFloat()).div(255).toVarying("cornerAO");
    const stored = baked && (lightScale === null ? baked.x : baked.w).mul(select(frontFacing, corners.x, corners.y));
    this.occlusion = stored && stored.mul(stored);
    const applied = this.occlusion && mix(float(1), this.occlusion, this.aoIntensity);
    // The lamps' irradiance: the map's light times the light each vertex carries where it has any, both sRGB-encoded.
    const carried = Fn((builder) =>
      builder.geometry.hasAttribute("lit") ? (sRGBTransferEOTF(attribute<"vec4">("lit", "vec4").xyz) as Node<"vec3">) : vec3(1),
    )();
    const irradiance = baked && lightScale !== null ? baked.xyz.mul(carried).mul(this.lampIntensity.mul(lightScale)) : null;
    this.reflections = reflections && new Reflections(this, reflections);
    const interior: Interior | null = irradiance || this.reflections ? { irradiance, radiance: this.reflections?.radiance ?? null } : null;
    const loader = new MaterialLoader();
    for (const batch of merged.batches) {
      const { material } = batch;
      if ("state" in material) {
        const mesh = new Mesh(
          geometryOf(batch),
          new MergedMaterial(
            this.table,
            material.state,
            batch.color !== null,
            batch.bakedUv && applied,
            batch.bakedUv ? interior : interior && { irradiance: null, radiance: interior.radiance },
          ),
        );
        mesh.position.fromArray(batch.origin);
        // The draw casts and receives where any of its materials does; the material table does the rest per material.
        const ids = new Set(batch.materialId);
        mesh.castShadow = merged.materials.some((m, id) => ids.has(id) && m.castShadow);
        mesh.receiveShadow = merged.materials.some((m, id) => ids.has(id) && m.receiveShadow);
        // Its depth first, as a child that hides with it.
        if (depthFirst(material.state, batch.index.length / 3)) {
          const depth = new Mesh(mesh.geometry, new DepthMaterial(mesh.material));
          depth.renderOrder = -1;
          depth.raycast = () => {};
          mesh.add(depth);
        }
        this.add(mesh);
      } else {
        const mesh = new Mesh(geometryOf(batch), loader.parse(material.kept));
        mesh.position.fromArray(batch.origin);
        mesh.castShadow = material.castShadow;
        mesh.receiveShadow = material.receiveShadow;
        this.add(mesh);
      }
    }
    const [first] = this.children;
    if (this.reflections && first) this.reflections.watch(first);
  }

  /** A merged mesh cannot be copied: load it again for another. */
  override clone(): this {
    throw new Error("@drawcall/mesh: a merged mesh cannot be cloned; load it again, or add the same one");
  }

  /** Free the meshes' geometries and materials and the table's textures. */
  dispose(): void {
    this.traverse((node) => {
      if (!(node instanceof Mesh)) return;
      node.geometry.dispose();
      node.material.dispose();
    });
    this.table.dispose();
    this.reflections?.dispose();
  }
}

/**
 * Whether a table batch of `state` and `triangles` draws its depth first: an opaque one that writes depth and tests it
 * as three does by default. An alpha-tested one would sample its maps for alpha twice, and one of a few triangles
 * shades too few pixels, either costing more than the shading it saves.
 */
function depthFirst(state: Record<string, number | boolean>, triangles: number): boolean {
  return (
    triangles >= 256 &&
    !state.transparent &&
    !state.alphaTested &&
    state.depthTest !== false &&
    state.depthWrite !== false &&
    state.depthFunc === LessEqualDepth
  );
}

/**
 * The geometry of `batch` as drawn, in the fewest bytes per vertex that keep what it draws: normals and tangents in a
 * byte per component, and each vertex's material ID and its corner AO, front and back from `baked`, in one `materialAO`
 * of 32 bits.
 */
function geometryOf(batch: DrawnBatch): BufferGeometry {
  const geometry = new BufferGeometry().setIndex(new BufferAttribute(batch.index, 1));
  const { position, normal, tangent, uv, color, materialId, bakedUv, baked, lit } = batch;
  geometry.setAttribute("position", new BufferAttribute(position, 3));
  // Four signed bytes a vertex, which normals as built are packed into.
  const bytes = (array: Float32Array | Int8Array, size: number) => {
    if (array instanceof Int8Array) return array;
    const out = new Int8Array((array.length / size) * 4);
    for (let i = 0; i < array.length; i++) out[4 * Math.floor(i / size) + (i % size)] = Math.round(array[i] * 127);
    return out;
  };
  geometry.setAttribute("normal", new InterleavedBufferAttribute(new InterleavedBuffer(bytes(normal, 3), 4), 3, 0, true));
  if (tangent) geometry.setAttribute("tangent", new BufferAttribute(bytes(tangent, 4), 4, true));
  if (uv) geometry.setAttribute("uv", new BufferAttribute(uv, 2));
  if (color) geometry.setAttribute("color", new BufferAttribute(color, 4, true));
  if (materialId) {
    const packed = new Uint32Array(materialId.length);
    for (let v = 0; v < packed.length; v++) packed[v] = materialId[v] + (baked ? baked[4 * v] * 2 ** 16 + baked[4 * v + 1] * 2 ** 24 : 0xffff0000);
    geometry.setAttribute("materialAO", new BufferAttribute(packed, 1));
  }
  if (bakedUv) geometry.setAttribute("bakedUv", new BufferAttribute(bakedUv, 2, true));
  if (batch.bakedBackUv) geometry.setAttribute("bakedBackUv", new BufferAttribute(batch.bakedBackUv, 2, true));
  if (lit) geometry.setAttribute("lit", new BufferAttribute(lit, 4, true));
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
