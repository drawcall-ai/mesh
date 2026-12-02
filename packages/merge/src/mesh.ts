import { Fn, attribute, frontFacing, select, texture, vec3, vec4 } from "three/tsl";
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
  LinearMipmapLinearFilter,
  MaterialLoader,
  Mesh,
  NoColorSpace,
  RedFormat,
  RGBFormat,
  RGBA_ASTC_4x4_Format,
  RGBA_BPTC_Format,
  SRGBColorSpace,
  UnsignedInt5999Type,
  type Node,
} from "three/webgpu";
import { DepthMaterial, MaterialTable, MergedMaterial } from "./material.ts";
import { ProbeSet } from "./probes.ts";
import { type BlockFormat, type DrawnBatch, type MergedData, type TextureData } from "./data.ts";

/** The name and `userData` a source material had, by material ID. */
export interface MaterialInfo {
  name: string;
  userData: Record<string, unknown>;
}

/** What a merged mesh and its clones share. */
interface Shared {
  materials: MaterialInfo[];
  occlusion: Node<"float"> | null;
  irradiance: Node<"vec3"> | null;
  table: MaterialTable;
  /** The baked maps' light and occlusion, bound by its materials. */
  maps: DataTexture[];
  probes: ProbeSet | null;
}

/**
 * A merged mesh: a group of a mesh per batch, each one draw. Table batches draw with a `MergedMaterial`, which reads
 * each vertex's material from the table by its `materialId`, with what was baked over them; an opaque one has a child
 * that draws its depth first. A clone, as three clones a group, draws the same geometries, materials, table and baked
 * maps, so that copies of a merged mesh, or a level of detail drawing it, cost nothing more; disposing one frees them
 * for all.
 */
export class MergedMesh extends Group {
  private shared: Shared | null = null;

  /** Made by `CachedMeshLoader`; without `merged`, empty, as three's `clone` makes one to copy into. */
  constructor(merged?: MergedData) {
    super();
    if (!merged) return;
    // No function made here names `merged`: the nodes made here would keep all of it alive, the texels and blocks that
    // the GPU holds once uploaded among it.
    const { format } = merged;
    const table = new MaterialTable(
      merged.materials,
      merged.textures.map((texture) => textureOf(format, texture)),
    );
    const { baked } = merged;
    const maps = baked?.maps;
    const lightMap = baked?.light && maps?.light ? mapTexture(maps.light, maps.width, maps.height, "light") : null;
    const occlusionMap = baked?.ao && maps?.occlusion ? mapTexture(maps.occlusion, maps.width, maps.height, "occlusion") : null;
    // What was baked at each fragment, of the side drawn: its vertices' values, or where they are -1 the baked maps'
    // at their place in them, a double-sided batch's backs places of their own.
    const bakedAt = <T extends "vec3" | "vec4">(type: T, name: string, mapped: (at: Node<"vec2">) => Node<T> | null, open: Node<T>) =>
      Fn((builder) => {
        const { geometry } = builder;
        const sided = <V extends "vec2" | "vec3" | "vec4">(type: V, front: string, back: string) =>
          geometry.hasAttribute(back) ? select(frontFacing, attribute<V>(front, type), attribute<V>(back, type)) : attribute<V>(front, type);
        const at = geometry.hasAttribute("bakedUv") ? sided("vec2", "bakedUv", "bakedBackUv") : null;
        const map = (at && mapped(at)) ?? open;
        if (!geometry.hasAttribute(name)) return map;
        const values = sided(type, name, `${name}Back`);
        return at ? select(values.x.lessThan(0), map, values) : values;
      })();
    const irradiance = baked?.light ? bakedAt("vec3", "bakedLight", (at) => lightMap && texture(lightMap, at).xyz, vec3(1)) : null;
    const bentMap = maps?.bent ?? null;
    // Occlusion, and the bent direction, which open surfaces have none of.
    const sky = baked?.ao
      ? bakedAt(
          "vec4",
          "bakedSky",
          (at) => (occlusionMap === null || bentMap === null ? null : vec4(texture(occlusionMap, at).x, table.sample(bentMap, at).xyz.mul(2).sub(1))),
          vec4(1, 0, 0, 0),
        )
      : null;
    const occlusion = sky && sky.x;
    // The baked bent direction at each fragment, in the merged mesh's space (see `Baked`).
    const bent = sky && sky.yzw;
    const probes = merged.probes?.faces ? new ProbeSet({ ...merged.probes, faces: merged.probes.faces }) : null;
    this.shared = {
      materials: merged.materials.map(({ name, userData }) => ({ name, userData })),
      occlusion,
      irradiance,
      table,
      maps: [lightMap, occlusionMap].filter((map) => map !== null),
      probes,
    };
    const loader = new MaterialLoader();
    for (const batch of merged.batches) {
      const { material } = batch;
      if ("state" in material) {
        // Batches baked over, the opaque ones, receive what was baked.
        const receives = batch.bakedUv !== null || batch.baked !== null;
        const mesh = new Mesh(
          geometryOf(batch, baked),
          new MergedMaterial(table, material.state, batch.color !== null, {
            ao: receives ? occlusion : null,
            bent: receives ? bent : null,
            light: receives ? irradiance : null,
            probes: probes?.lighting(batch.origin) ?? null,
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
        const mesh = new Mesh(geometryOf(batch, null), loader.parse(material.kept));
        mesh.position.fromArray(batch.origin);
        mesh.castShadow = material.castShadow;
        mesh.receiveShadow = material.receiveShadow;
        this.add(mesh);
      }
    }
  }

  /**
   * The source materials of the table, by material ID: one row per material and the shadow flags of the meshes that
   * used it, so a material can appear more than once.
   */
  get materials(): readonly MaterialInfo[] {
    return this.shared?.materials ?? [];
  }

  /**
   * The baked AO at each fragment of the table's surfaces, where AO was baked: the share of a uniform sky's irradiance
   * reaching it, from 0 to 1 (open), which dims the scene's environment and ambient light.
   */
  get occlusion(): Node<"float"> | null {
    return this.shared?.occlusion ?? null;
  }

  /** The baked irradiance of the source's lights at each fragment of the table's surfaces, where lights were baked. */
  get irradiance(): Node<"vec3"> | null {
    return this.shared?.irradiance ?? null;
  }

  override copy(source: this, recursive?: boolean): this {
    super.copy(source, recursive);
    this.shared = source.shared;
    return this;
  }

  /** Free the meshes' geometries and materials, the table's textures, the baked maps and the probes, its clones' too. */
  dispose(): void {
    this.traverse((node) => {
      if (!(node instanceof Mesh)) return;
      node.geometry.dispose();
      node.material.dispose();
    });
    if (!this.shared) return;
    this.shared.table.dispose();
    for (const map of this.shared.maps) map.dispose();
    this.shared.probes?.dispose();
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
 * byte per component. Attributes of one type share a buffer, so that a batch with everything binds 8 vertex buffers,
 * WebGPU's least limit: position, normal and tangent, uv, colour, material, both places in the baked map, and the
 * baked values of each side.
 */
function geometryOf(batch: DrawnBatch, baked: MergedData["baked"]): BufferGeometry {
  // Indices in two bytes where they fit.
  const index = batch.position.length / 3 <= 65536 ? Uint16Array.from(batch.index) : batch.index;
  const geometry = new BufferGeometry().setIndex(new BufferAttribute(index, 1));
  const { position, normal, tangent, uv, color, materialId, bakedUv, bakedBackUv } = batch;
  const vertices = position.length / 3;
  geometry.setAttribute("position", new BufferAttribute(position, 3));
  // Four signed bytes a vertex for the normal, which normals as built are packed into, and four for the tangent.
  const directions = new Int8Array(vertices * (tangent ? 8 : 4));
  const pack = (array: Float32Array | Int8Array, size: number, at: number) => {
    for (let v = 0; v < vertices; v++)
      for (let k = 0; k < size; k++) {
        const value = array[(array instanceof Int8Array ? 4 : size) * v + k];
        directions[(tangent ? 8 : 4) * v + at + k] = array instanceof Int8Array ? value : Math.round(value * 127);
      }
  };
  pack(normal, 3, 0);
  if (tangent) pack(tangent, 4, 4);
  const packed = new InterleavedBuffer(directions, tangent ? 8 : 4);
  geometry.setAttribute("normal", new InterleavedBufferAttribute(packed, 3, 0, true));
  if (tangent) geometry.setAttribute("tangent", new InterleavedBufferAttribute(packed, 4, 4, true));
  if (uv) geometry.setAttribute("uv", new BufferAttribute(uv, 2));
  if (color) geometry.setAttribute("color", new BufferAttribute(color, 4, true));
  // A uint32 per vertex, as vertex formats have no single uint16.
  if (materialId) geometry.setAttribute("materialId", new BufferAttribute(Uint32Array.from(materialId), 1));
  if (bakedUv) {
    const places = bakedBackUv ? new Uint16Array(vertices * 4) : bakedUv;
    if (bakedBackUv) for (let v = 0; v < vertices; v++) places.set([bakedUv[2 * v], bakedUv[2 * v + 1], bakedBackUv[2 * v], bakedBackUv[2 * v + 1]], 4 * v);
    const buffer = new InterleavedBuffer(places, bakedBackUv ? 4 : 2);
    geometry.setAttribute("bakedUv", new InterleavedBufferAttribute(buffer, 2, 0, true));
    if (bakedBackUv) geometry.setAttribute("bakedBackUv", new InterleavedBufferAttribute(buffer, 2, 2, true));
  }
  // The baked values, floats, as three r187 widens a Uint16Array of half floats to 32 bits whatever its format says:
  // the light's and AO's as attributes apart, as an attribute holds four at most, those `baked` asks for of those
  // baked, AO's four last (see `channelsOf`).
  const values = (array: Float32Array | null, side: string) => {
    if (!array || !baked) return;
    const stride = array.length / vertices;
    const buffer = new InterleavedBuffer(array, stride);
    if (baked.light) geometry.setAttribute(`bakedLight${side}`, new InterleavedBufferAttribute(buffer, 3, 0));
    if (baked.ao) geometry.setAttribute(`bakedSky${side}`, new InterleavedBufferAttribute(buffer, 4, stride - 4));
  };
  values(batch.baked, "");
  values(batch.bakedBack, "Back");
  geometry.computeBoundingSphere();
  return geometry;
}

/**
 * A baked map as a texture its materials bind: light as RGB9E5, filtered without mip levels, as light is seen up close;
 * occlusion as half floats, with mip levels the GPU averages, as AO is seen from afar. Its texels are let go once
 * uploaded, as only the GPU reads them.
 */
function mapTexture(texels: Uint32Array<ArrayBuffer> | Uint16Array<ArrayBuffer>, width: number, height: number, kind: "light" | "occlusion"): DataTexture {
  const light = kind === "light";
  const texture = new DataTexture(texels, width, height, light ? RGBFormat : RedFormat, light ? UnsignedInt5999Type : HalfFloatType);
  Object.assign(texture, {
    wrapS: ClampToEdgeWrapping,
    wrapT: ClampToEdgeWrapping,
    magFilter: LinearFilter,
    minFilter: light ? LinearFilter : LinearMipmapLinearFilter,
    generateMipmaps: !light,
  });
  texture.onUpdate = () => {
    texture.image.data = null;
  };
  texture.needsUpdate = true;
  return texture;
}

function textureOf(format: BlockFormat, { name, srgb, width, height, sampler, levels }: TextureData): CompressedTexture {
  const mipmaps = levels.map((data, level) => ({ data, width: Math.max(1, width >> level), height: Math.max(1, height >> level) }));
  const texture = new CompressedTexture(mipmaps, width, height, format === "astc" ? RGBA_ASTC_4x4_Format : RGBA_BPTC_Format);
  texture.name = name;
  texture.colorSpace = srgb ? SRGBColorSpace : NoColorSpace;
  Object.assign(texture, sampler);
  texture.needsUpdate = true;
  return texture;
}
