import { bindless, type BindlessTextures } from "@drawcall/bindless";
import { Fn, attribute, float, mix, normalMap, positionLocal, storage, uint, uv, vec2, vec3, vec4, vertexColor } from "three/tsl";
import {
  EnvironmentNode,
  MeshBasicNodeMaterial,
  Node,
  MeshPhysicalNodeMaterial,
  PhysicalLightingModel,
  StorageBufferAttribute,
  type NodeBuilder,
  type Renderer,
  type CompressedTexture,
  type StorageBufferNode,
} from "three/webgpu";
import { SLOTS, type MaterialData, type Slot } from "./data.ts";
import type { Reflections } from "./reflections.ts";

/** Each vertex's index into the material table: the source material it was drawn with, for nodes of your own. */
export const materialId: Node<"uint"> = attribute<"uint">("materialId", "uint");

/**
 * vec4s per material: colour and opacity; emission and roughness; metalness, occlusion intensity and normal scale;
 * alpha test, casts and receives shadows, index of refraction; specular colour and intensity; then two uv transform
 * rows per slot.
 */
const STRIDE = 5 + 2 * SLOTS.length;

/**
 * The material table of a merged mesh: per material its factors and the handles of its textures, which register with
 * the bindless textures of the renderer that first compiles a material of it.
 */
export class MaterialTable {
  /** Per material the handle of its texture in each slot, once registered. */
  private readonly handles: Uint32Array;
  private readonly handleBuffer: StorageBufferAttribute;
  private readonly factorBuffer: StorageBufferAttribute;
  /** The table as the shader reads it, a node per buffer, which every read shares as one binding. */
  private readonly factorNode: StorageBufferNode<"vec4">;
  private readonly handleNode: StorageBufferNode<"uint">;
  private registered: { renderer: Renderer; textures: BindlessTextures; byTexture: number[] } | null = null;

  constructor(
    private readonly materials: MaterialData[],
    private compressed: CompressedTexture[],
  ) {
    this.handles = new Uint32Array(materials.length * SLOTS.length);
    const factors = new Float32Array(materials.length * STRIDE * 4);
    materials.forEach((m, i) => {
      const at = i * STRIDE * 4;
      factors.set(
        [
          ...[...m.color, m.opacity, ...m.emissive, m.roughness],
          ...[m.metalness, m.aoMapIntensity, ...m.normalScale, m.alphaTest, +m.castShadow, +m.receiveShadow, m.ior],
          ...[...m.specularColor, m.specularIntensity],
        ],
        at,
      );
      SLOTS.forEach((slot, s) => {
        const t = m.maps[slot]?.transform ?? [1, 0, 0, 0, 1, 0];
        factors.set([t[0], t[1], t[2], 0, t[3], t[4], t[5], 0], at + (5 + 2 * s) * 4);
      });
    });
    this.handleBuffer = new StorageBufferAttribute(this.handles, 1);
    this.factorBuffer = new StorageBufferAttribute(factors, 4);
    this.factorNode = storage(this.factorBuffer, "vec4", materials.length * STRIDE).toReadOnly();
    this.handleNode = storage(this.handleBuffer, "uint", this.handles.length).toReadOnly();
  }

  /** Factor vec4 `k` of the material each vertex was drawn with. */
  factor(k: number): Node<"vec4"> {
    return this.factorNode.element(materialId.mul(STRIDE).add(k));
  }

  /** The texel of `slot` of each fragment's material, at its uv as that material transforms it. */
  texel(slot: Slot): Node<"vec4"> {
    const s = SLOTS.indexOf(slot);
    return Fn((builder) => {
      const textures = this.register(builder.renderer);
      const point = vec3(uv(), 1);
      const at = vec2(this.factor(5 + 2 * s).xyz.dot(point), this.factor(6 + 2 * s).xyz.dot(point));
      return textures.sample(this.handleNode.element(materialId.mul(SLOTS.length).add(s)), at);
    })();
  }

  /** Table texture `index`, sampled at `at` in each fragment. */
  sample(index: number, at: Node<"vec2">): Node<"vec4"> {
    return Fn((builder) => {
      const textures = this.register(builder.renderer);
      const registered = this.registered;
      if (!registered) throw new Error("@drawcall/mesh: a merged mesh's textures did not register");
      return textures.sample(uint(registered.byTexture[index]), at);
    })();
  }

  /** Free the table's textures and buffers. */
  dispose(): void {
    this.factorBuffer.dispose();
    this.handleBuffer.dispose();
    if (this.registered) for (const handle of this.registered.byTexture) this.registered.textures.release(handle);
    for (const texture of this.compressed) texture.dispose();
    this.compressed = [];
    this.registered = null;
  }

  /**
   * Register the textures with `renderer`'s bindless textures, at the first compile, and put their handles in the
   * table. The bindless textures draw their own copies, so the textures and their CPU data are freed.
   */
  private register(renderer: Renderer): BindlessTextures {
    if (this.registered) {
      if (this.registered.renderer !== renderer) throw new Error("@drawcall/mesh: a merged mesh draws with the one renderer that first drew it");
      return this.registered.textures;
    }
    const textures = bindless(renderer);
    const byTexture: number[] = [];
    try {
      for (const texture of this.compressed) byTexture.push(textures.register(texture));
    } catch (error) {
      for (const handle of byTexture) textures.release(handle);
      throw error;
    }
    for (const texture of this.compressed) {
      texture.dispose();
      texture.mipmaps = [];
    }
    this.compressed = [];
    this.materials.forEach((material, i) =>
      SLOTS.forEach((slot, s) => {
        const map = material.maps[slot];
        if (map) this.handles[i * SLOTS.length + s] = byTexture[map.texture];
      }),
    );
    this.handleBuffer.needsUpdate = true;
    this.registered = { renderer, textures, byTexture };
    return textures;
  }
}

/**
 * The table's materials drawn under one pipeline state: a physical node material whose every input the table gives,
 * with only the specular reflection of its physical features, which standard materials' rows set as a standard
 * material reflects. A `MergedMesh` makes it; add nodes of your own to it, such as to its `colorNode`. Shadow passes
 * place vertices by its `castShadowPositionNode`, which a `positionNode` of your own does not change.
 */
export class MergedMaterial extends MeshPhysicalNodeMaterial {
  /** The table's colour times its map, with the map's alpha; vertex colours multiply after, and opacity is `opacityNode`. */
  declare colorNode: Node<"vec4">;

  /** Made by a `MergedMesh`. */
  constructor(
    table: MaterialTable,
    state: Record<string, number | boolean>,
    vertexColors: boolean,
    occlusion: Node<"float"> | null,
    private readonly interior: Interior | null = null,
  ) {
    super();
    const { alphaTested, maps, ...values } = state;
    this.setValues(values);
    this.vertexColors = vertexColors;
    // The slots every material of the draw has a texture in, which it alone samples.
    const has = (slot: Slot) => (Number(maps) & (1 << SLOTS.indexOf(slot))) !== 0;
    const [base, light, surface, flags, specular] = [0, 1, 2, 3, 4].map((k) => table.factor(k));
    const map = has("map") ? table.texel("map") : vec4(1);
    const orm = has("ormMap") ? table.texel("ormMap") : vec4(1);
    // three multiplies in vertex colours after the colour node.
    this.colorNode = vec4(base.xyz.mul(map.xyz), map.w);
    this.opacityNode = base.w;
    if (alphaTested) {
      this.alphaTestNode = flags.x;
      // Shadow passes test alpha only through this, and three tests the map's alpha alone there.
      this.maskShadowNode = map.w.greaterThan(flags.x);
    }
    const metalness = surface.x.mul(orm.z);
    this.metalnessNode = metalness;
    const emissive = light.xyz.mul(has("emissiveMap") ? table.texel("emissiveMap").xyz : vec3(1));
    // The lamps' irradiance reflected diffusely, which three would otherwise darken by AO with the rest of indirect light:
    // times the diffuse colour as three makes it, from the colour node as it is when the material compiles.
    const { irradiance } = interior ?? {};
    const diffuse = Fn(() => {
      const color = vec3(this.colorNode.xyz).mul(vertexColors ? vertexColor().xyz : vec3(1));
      return color
        .mul(float(1).sub(metalness))
        .mul(irradiance ?? vec3(0))
        .div(Math.PI);
    });
    this.emissiveNode = interior ? emissive.mul(interior.emission).add(irradiance ? diffuse() : vec3(0)) : emissive;
    this.roughnessNode = light.w.mul(orm.y);
    this.iorNode = flags.w;
    this.specularColorNode = specular.xyz;
    this.specularIntensityNode = specular.w;
    // three applies the occlusion node to indirect light only.
    const mapped = mix(float(1), orm.x, surface.y);
    this.aoNode = occlusion ? mapped.mul(occlusion) : mapped;
    if (has("normalMap")) this.normalNode = normalMap(table.texel("normalMap").xyz, surface.zw);
    // Materials that cast no shadow collapse to a point in shadow passes; those that receive none ignore shadows.
    this.castShadowPositionNode = positionLocal.mul(flags.y);
    // three calls it with the shadow, which @types/three leaves out.
    this.receivedShadowNode = (shadow?: Node<"float">) => {
      if (!shadow) throw new Error("@drawcall/mesh: three gave no shadow to receive");
      return mix(float(1), shadow, flags.z);
    };
  }

  /** An interior reflects its rooms alone, as its mesh's reflections give them when it compiles, rather than the scene's environment. */
  override setupEnvironment(builder: NodeBuilder): EnvironmentNode | null {
    if (!this.interior) return super.setupEnvironment(builder);
    const reflections = this.interior.reflections();
    return reflections && new RoomLight(reflections.radiance);
  }

  /** A new set of reflections compiles the material again. */
  override customProgramCacheKey(): string {
    return `${super.customProgramCacheKey()} ${this.interior?.reflections()?.id ?? ""}`;
  }

  override setupLightingModel(): PhysicalLightingModel {
    return this.interior ? new InteriorLighting() : super.setupLightingModel();
  }

  override setup(builder: NodeBuilder): void {
    invariant(builder);
    super.setup(builder);
  }

  /** A merged material belongs to its merged mesh's table. */
  override clone(): this {
    throw new Error("@drawcall/mesh: a merged material cannot be cloned; add nodes to it instead");
  }
}

/** What an interior's materials add: its lamps' irradiance, where they have it, and the rooms they reflect, once given. */
export interface Interior {
  irradiance: Node<"vec3"> | null;
  reflections: () => Reflections | null;
  /** How bright its emissive materials, its lamps' shades, glow, which dim with the lamps. */
  emission: Node<"float">;
}

/** Whether `value` is a node of `type` as `builder` builds it. */
function isNodeOf<T extends "vec3" | "float">(value: unknown, type: T, builder: NodeBuilder): value is Node<T> {
  return value instanceof Node && value.getNodeType(builder) === type;
}

/** The node of `type` at `path` in the lighting context `builder` builds in, which @types/three leaves untyped. */
function contextNode<T extends "vec3" | "float">(builder: NodeBuilder, type: T, ...path: string[]): Node<T> {
  let value: unknown = builder.context;
  for (const name of path) value = typeof value === "object" && value !== null ? Reflect.get(value, name) : undefined;
  if (!isNodeOf(value, type, builder)) throw new Error(`@drawcall/mesh: three's lighting context has no ${type} ${path.join(".")}`);
  return value;
}

/** The room an interior reflects, as three's environment would light it, without the irradiance an environment adds. */
class RoomLight extends EnvironmentNode {
  constructor(private readonly radiance: Node<"vec3">) {
    super(radiance);
  }

  override setup(builder: NodeBuilder): null {
    const radiance = contextNode(builder, "vec3", "radiance");
    radiance.assign(radiance.add(this.radiance));
    return null;
  }
}

/**
 * Lighting inside, where the light from outside arrives baked, as the sky light the emissive node adds: the scene's
 * ambient lights, such as a HemisphereLight, light only the outside, and the reflected room keeps its own light.
 */
class InteriorLighting extends PhysicalLightingModel {
  override ambientOcclusion(builder: NodeBuilder): void {
    contextNode(builder, "vec3", "reflectedLight", "indirectDiffuse").assign(vec3(0));
  }
}

/**
 * The depth a merged material draws, alone, which its draw draws first: one draw has no order three can sort front to
 * back, and with its depth drawn first it shades each pixel once. It reads the merged material's position, side, polygon
 * offset and what it discards by, `maskNode` and `alphaTestNode`, as they are at each compile, so that nodes added to
 * the merged material later move and cut out its depth alike. A discard elsewhere, such as in a colour node, it does
 * not see.
 */
export class DepthMaterial extends MeshBasicNodeMaterial {
  constructor(source: MergedMaterial) {
    super();
    this.colorWrite = false;
    const read = (name: keyof MergedMaterial, value: () => unknown) =>
      // Its own fields are set once by three's constructors, then read through to the merged material.
      Object.defineProperty(this, name, { enumerable: true, get: value, set: () => {} });
    for (const name of [
      "positionNode",
      "side",
      "maskNode",
      "alphaTestNode",
      "vertexColors",
      "polygonOffset",
      "polygonOffsetFactor",
      "polygonOffsetUnits",
      "version",
    ] as const)
      read(name, () => source[name]);
    // Alpha testing reads the colour's alpha; without it, the colour, and any costly shading added to it, would only
    // be computed for nothing.
    read("colorNode", () => (source.alphaTestNode ? source.colorNode : null));
    read("opacityNode", () => (source.alphaTestNode ? source.opacityNode : null));
  }

  override setup(builder: NodeBuilder): void {
    invariant(builder);
    super.setup(builder);
  }
}

/**
 * Make the position `builder` builds invariant: a draw's colour is tested against the depth its `DepthMaterial` drew
 * first, and only positions invariant in both pipelines are the same to the bit, which without it some GPUs compute a
 * hair apart, the colour flickering out where its depth falls behind.
 */
function invariant(builder: NodeBuilder): void {
  // three reads the flag from the builder's context, which its types leave untyped.
  const context: unknown = builder.context;
  if (typeof context !== "object" || context === null) throw new Error("@drawcall/mesh: three's node builder has no context");
  Reflect.set(context, "invariant", true);
}
