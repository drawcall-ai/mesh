import { Fn, attribute, float, frontFacing, select, texture, vec3, vec4 } from "three/tsl";
import {
  BufferAttribute,
  BufferGeometry,
  InterleavedBuffer,
  InterleavedBufferAttribute,
  ClampToEdgeWrapping,
  CompressedTexture,
  DataTexture,
  Group,
  HalfFloatType,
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
} from "three/webgpu";
import { DepthMaterial, MaterialTable, MergedMaterial } from "./material.ts";
import { ProbeSet } from "./probes.ts";
import { channelsOf, type BlockFormat, type DrawnBatch, type LightMap, type MergedData, type TextureData } from "./data.ts";

/** The name and `userData` a source material had, by material ID. */
export interface MaterialInfo {
  name: string;
  userData: Record<string, unknown>;
}

/**
 * A merged mesh: a group of a mesh per batch, each one draw. Table batches draw with a `MergedMaterial`, which reads
 * each vertex's material from the table by its `materialId`, with what was baked over them; an opaque one has a child
 * that draws its depth first.
 */
export class MergedMesh extends Group {
  /**
   * The source materials of the table, by material ID: one row per material and the shadow flags of the meshes that
   * used it, so a material can appear more than once.
   */
  readonly materials: MaterialInfo[];
  /**
   * The baked AO at each fragment of the table's surfaces, where AO was baked: the share of a uniform sky's irradiance
   * reaching it, from 0 to 1 (open), which dims the scene's environment and ambient light.
   */
  readonly occlusion: Node<"float"> | null;
  /** The baked irradiance of the source's lights at each fragment of the table's surfaces, where lights were baked. */
  readonly irradiance: Node<"vec3"> | null;
  private readonly table: MaterialTable;
  /** The baked light, bound by its materials. */
  private readonly lightMap: DataTexture | null;
  private readonly probes: ProbeSet | null;

  /** Made by `CachedMeshLoader`. */
  constructor(merged: MergedData) {
    super();
    this.table = new MaterialTable(
      merged.materials,
      merged.textures.map((texture) => textureOf(merged.format, texture)),
    );
    this.materials = merged.materials.map(({ name, userData }) => ({ name, userData }));
    const { baked } = merged;
    const lightMap = (this.lightMap = baked?.light?.map ? lightTextureOf(baked.light.map) : null);
    // What was baked at each fragment, of the side drawn: its vertices' values, or where they are -1 the baked maps'
    // at their place in them, a double-sided batch's backs places of their own. Light first, then AO.
    const channels = baked ? channelsOf(baked) : 0;
    const bakedAt = <T extends "vec3" | "float">(mapped: (at: Node<"vec2">) => Node<T> | null, stored: (values: Node<"vec4">) => Node<T>, open: Node<T>) =>
      Fn((builder) => {
        const { geometry } = builder;
        const sided = <V extends "vec2" | "float" | "vec3" | "vec4">(type: V, front: string, back: string) =>
          geometry.hasAttribute(back) ? select(frontFacing, attribute<V>(front, type), attribute<V>(back, type)) : attribute<V>(front, type);
        const at = geometry.hasAttribute("bakedUv") ? sided("vec2", "bakedUv", "bakedBackUv") : null;
        const map = (at && mapped(at)) ?? open;
        if (!geometry.hasAttribute("baked")) return map;
        const values =
          channels === 4
            ? sided("vec4", "baked", "bakedBack")
            : channels === 3
              ? vec4(sided("vec3", "baked", "bakedBack"), 1)
              : vec4(sided("float", "baked", "bakedBack"));
        return at ? select(values.x.lessThan(0), map, stored(values)) : stored(values);
      })();
    this.irradiance = baked?.light
      ? bakedAt(
          (at) => lightMap && texture(lightMap, at).xyz,
          (values) => values.xyz,
          vec3(1),
        )
      : null;
    const aoMap = baked?.ao?.map ?? null;
    this.occlusion = baked?.ao
      ? bakedAt(
          (at) => (aoMap === null ? null : this.table.sample(aoMap, at).x.pow(2)),
          (values) => (channels === 4 ? values.w : values.x),
          float(1),
        )
      : null;
    this.probes = merged.probes?.faces ? new ProbeSet({ ...merged.probes, faces: merged.probes.faces }) : null;
    const loader = new MaterialLoader();
    for (const batch of merged.batches) {
      const { material } = batch;
      if ("state" in material) {
        // Batches baked over, the opaque ones, receive what was baked.
        const receives = batch.bakedUv !== null || batch.baked !== null;
        const mesh = new Mesh(
          geometryOf(batch),
          new MergedMaterial(this.table, material.state, batch.color !== null, {
            ao: receives ? this.occlusion : null,
            light: receives ? this.irradiance : null,
            probes: this.probes?.lighting(batch.origin) ?? null,
          }),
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
  }

  /** A merged mesh cannot be copied: load it again for another. */
  override clone(): this {
    throw new Error("@drawcall/mesh: a merged mesh cannot be cloned; load it again, or add the same one");
  }

  /** Free the meshes' geometries and materials, the table's textures, the baked light and the probes. */
  dispose(): void {
    this.traverse((node) => {
      if (!(node instanceof Mesh)) return;
      node.geometry.dispose();
      node.material.dispose();
    });
    this.table.dispose();
    this.lightMap?.dispose();
    this.probes?.dispose();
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
  // Floats: three r187 widens a Uint16Array of half floats to 32 bits, whatever its format says.
  const values = (array: Float32Array) => new BufferAttribute(array, array.length / vertices);
  if (baked) geometry.setAttribute("baked", values(baked));
  if (bakedBack) geometry.setAttribute("bakedBack", values(bakedBack));
  geometry.computeBoundingSphere();
  return geometry;
}

/** The baked light as a texture its materials bind, filtered without mip levels: light is seen up close. */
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
