import { Fn, attribute, float, frontFacing, mix, select, texture, uniform, vec4 } from "three/tsl";
import {
  BufferAttribute,
  Color,
  BufferGeometry,
  InterleavedBuffer,
  InterleavedBufferAttribute,
  ClampToEdgeWrapping,
  CompressedTexture,
  DataTexture,
  DataUtils,
  Float16BufferAttribute,
  Group,
  HalfFloatType,
  type Object3D,
  LessEqualDepth,
  LinearFilter,
  MaterialLoader,
  Mesh,
  NoColorSpace,
  RED_RGTC1_Format,
  RGBAFormat,
  RGBA_ASTC_4x4_Format,
  RGBA_BPTC_Format,
  SRGBColorSpace,
  type Node,
  type UniformNode,
} from "three/webgpu";
import { DepthMaterial, MaterialTable, MergedMaterial, type Interior } from "./material.ts";
import { Reflections, type ReflectionCapture } from "./reflections.ts";
import { type BlockFormat, type DrawnBatch, type LightMap, type MergedData, type TextureData } from "./data.ts";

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
  /**
   * What the bake left at each fragment of the table's surfaces, from 0 to 1, where the mesh was baked: outside, the
   * ambient occlusion; inside, the share of the sky's light reaching it.
   */
  readonly occlusion: Node<"float"> | null;
  /** How much of outside `occlusion` the materials apply, from 0 (none) to 1 (all, the default). */
  readonly aoIntensity: UniformNode<"float"> = uniform(1);
  /**
   * Inside, the irradiance of the open sky, which the baked share of it reaching each point scales, as three's
   * HemisphereLight gives irradiance by its colour times its intensity. Set it from the light outside.
   */
  readonly skyLight: UniformNode<"color", Color> = uniform(new Color(1, 1, 1));
  /** How bright the baked lamps of an inside shine, 1 as baked: 0 turns them off. */
  readonly lampIntensity: UniformNode<"float"> = uniform(1);
  /** The rooms an inside reflects, once `reflect` gave them: `update` captures them again. */
  reflections: Reflections | null = null;
  private readonly table: MaterialTable;
  /** An inside's baked light, bound by its materials. */
  private readonly lightMap: DataTexture | null;
  /** Whether it is a baked inside, and its first mesh, whose frames reflections capture after. */
  private readonly interior: boolean;
  private readonly first: Object3D | null;

  /** Made by `CachedMeshLoader`. */
  constructor(merged: MergedData) {
    super();
    this.table = new MaterialTable(
      merged.materials,
      merged.textures.map((texture) => textureOf(merged.format, texture)),
    );
    this.materials = merged.materials.map(({ name, userData }) => ({ name, userData }));
    const { baked } = merged;
    const lightMap = (this.lightMap = baked?.kind === "light" && baked.map ? lightTextureOf(baked.map) : null);
    // What was baked at each fragment, of the side drawn: its vertices' values, or where they are -1 the baked map's at
    // their place in it, a double-sided batch's backs places of their own. AO or sky light first, then lamplight.
    const value = Fn((builder) => {
      const { geometry } = builder;
      const sided = <T extends "vec2" | "vec4">(type: T, front: string, back: string) =>
        geometry.hasAttribute(back) ? select(frontFacing, attribute<T>(front, type), attribute<T>(back, type)) : attribute<T>(front, type);
      const at = geometry.hasAttribute("bakedUv") ? sided("vec2", "bakedUv", "bakedBackUv") : null;
      const map = at && (lightMap ? texture(lightMap, at) : baked?.kind === "ao" && baked.map !== null ? this.table.sample(baked.map, at) : null);
      if (!geometry.hasAttribute("baked")) return map ?? vec4(1);
      const values = sided("vec4", "baked", "bakedBack");
      return map ? select(values.x.lessThan(0), map, values) : values;
    })();
    this.occlusion = baked && value.x;
    const irradiance = baked?.kind === "light" ? this.skyLight.mul(value.x).add(value.yzw.mul(this.lampIntensity)) : null;
    const applied = baked?.kind === "ao" ? mix(float(1), value.x, this.aoIntensity) : null;
    const interior: Interior | null = irradiance ? { irradiance, reflections: () => this.reflections, emission: this.lampIntensity } : null;
    this.interior = interior !== null;
    const loader = new MaterialLoader();
    for (const batch of merged.batches) {
      const { material } = batch;
      if ("state" in material) {
        // Batches baked over, the opaque ones, receive what was baked.
        const receives = batch.bakedUv !== null || batch.baked !== null;
        const mesh = new Mesh(
          geometryOf(batch),
          new MergedMaterial(
            this.table,
            material.state,
            batch.color !== null,
            receives ? applied : null,
            receives ? interior : interior && { ...interior, irradiance: null },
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
    this.first = first ?? null;
  }

  /**
   * Reflect the rooms of a baked inside, rather than the scene's environment, which is the outside: a cubemap captured
   * in each room's box, at its centre or where it says, one a frame from the next frame it draws in, each fragment reflecting the box that
   * holds it, or the nearest, projected onto that box so that reflections line up with its walls.
   */
  reflect(captures: ReflectionCapture[]): Reflections {
    if (!this.interior) throw new Error("@drawcall/mesh: only a mesh baked with bake: { inside } reflects its rooms");
    this.reflections?.dispose();
    const reflections = (this.reflections = new Reflections(this, captures));
    if (this.first) reflections.watch(this.first);
    this.traverse((node) => {
      if (node instanceof Mesh && node.material instanceof MergedMaterial) node.material.needsUpdate = true;
    });
    return reflections;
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
    this.lightMap?.dispose();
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
 * byte per component.
 */
function geometryOf(batch: DrawnBatch): BufferGeometry {
  // Indices in two bytes where they fit.
  const index = batch.position.length / 3 <= 65536 ? Uint16Array.from(batch.index) : batch.index;
  const geometry = new BufferGeometry().setIndex(new BufferAttribute(index, 1));
  const { position, normal, tangent, uv, color, materialId, bakedUv, bakedBackUv, baked, bakedBack } = batch;
  const vertices = position.length / 3;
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
  // A uint32 per vertex, as vertex formats have no single uint16.
  if (materialId) geometry.setAttribute("materialId", new BufferAttribute(Uint32Array.from(materialId), 1));
  if (bakedUv) geometry.setAttribute("bakedUv", new BufferAttribute(bakedUv, 2, true));
  if (bakedBackUv) geometry.setAttribute("bakedBackUv", new BufferAttribute(bakedBackUv, 2, true));
  // Light as half floats; AO as floats, as vertex formats have no single half float.
  const values = (array: Float32Array) =>
    array.length === vertices ? new BufferAttribute(array, 1) : new Float16BufferAttribute(Uint16Array.from(array, DataUtils.toHalfFloat), 4);
  if (baked) geometry.setAttribute("baked", values(baked));
  if (bakedBack) geometry.setAttribute("bakedBack", values(bakedBack));
  geometry.computeBoundingSphere();
  return geometry;
}

/** An inside's baked light as a texture its materials bind, filtered without mip levels: the rooms are seen up close. */
function lightTextureOf({ width, height, texels }: LightMap): DataTexture {
  const texture = new DataTexture(texels, width, height, RGBAFormat, HalfFloatType);
  Object.assign(texture, { wrapS: ClampToEdgeWrapping, wrapT: ClampToEdgeWrapping, magFilter: LinearFilter, minFilter: LinearFilter, generateMipmaps: false });
  texture.needsUpdate = true;
  return texture;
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
