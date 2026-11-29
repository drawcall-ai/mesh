import { bindless, type BindlessTextures } from "@drawcall/bindless";
import {
  Fn,
  attribute,
  context,
  dFdx,
  diffuseColor,
  diffuseContribution,
  float,
  materialEnvIntensity,
  metalness,
  mat3,
  mix,
  normalGeometry,
  normalMap,
  normalViewGeometry,
  normalWorld,
  cameraWorldMatrix,
  positionGeometry,
  positionLocal,
  positionView,
  select,
  specularColor,
  specularF90,
  storage,
  uint,
  uv,
  vec2,
  vec3,
  vec4,
} from "three/tsl";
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
import type { ProbeLighting } from "./probes.ts";

/** Each vertex's index into the material table: the source material it was drawn with, for nodes of your own. */
export const materialId: Node<"uint"> = attribute<"uint">("materialId", "uint");

/**
 * The rotation from the merged mesh's space to view space at each fragment, however the mesh is placed: by its world
 * matrix, or per instance, as by an `InstancedMesh` or a level of detail drawing copies of it, which its world matrix
 * does not hold. The surface's normal and its tangent along the screen's x are the same vectors in both spaces, rotated,
 * so their frames give the rotation; a placement that scales does so uniformly. Use it where nothing branches, as it
 * reads derivatives.
 */
export const meshToView: Node<"mat3"> = Fn(() => {
  const frame = (normal: Node<"vec3">, along: Node<"vec3">) => {
    const n = normal.normalize();
    const t = along.sub(n.mul(n.dot(along))).normalize();
    return mat3(t, n, t.cross(n));
  };
  return frame(normalViewGeometry, dFdx(positionView)).mul(frame(normalGeometry, dFdx(positionGeometry)).transpose());
})();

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
  private registered: Registered | null = null;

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
      const { textures } = this.register(builder.renderer);
      const point = vec3(uv(), 1);
      const at = vec2(this.factor(5 + 2 * s).xyz.dot(point), this.factor(6 + 2 * s).xyz.dot(point));
      return textures.sample(this.handleNode.element(materialId.mul(SLOTS.length).add(s)), at);
    })();
  }

  /** Table texture `index`, sampled at `at` in each fragment. */
  sample(index: number, at: Node<"vec2">): Node<"vec4"> {
    return Fn((builder) => {
      const { textures, byTexture } = this.register(builder.renderer);
      return textures.sample(uint(byTexture[index]), at);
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
  private register(renderer: Renderer): Registered {
    if (this.registered) {
      if (this.registered.renderer !== renderer) throw new Error("@drawcall/mesh: a merged mesh draws with the one renderer that first drew it");
      return this.registered;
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
    return this.registered;
  }
}

/** A table's textures registered with a renderer's bindless textures: each texture's handle by its index. */
interface Registered {
  renderer: Renderer;
  textures: BindlessTextures;
  byTexture: number[];
}

/**
 * What a table batch receives of what was baked over its merged mesh, each null where it has none: AO, which dims the
 * scene's environment and ambient light as three's `aoMap` does, and its bent direction, along which the environment
 * lights it; the baked light's irradiance, which adds to indirect diffuse light, its occlusion baked in; and the
 * reflection probes, which reflect in place of the scene's environment in their boxes.
 */
export interface Received {
  ao: Node<"float"> | null;
  bent: Node<"vec3"> | null;
  light: Node<"vec3"> | null;
  probes: ProbeLighting | null;
}

/**
 * The table's materials drawn under one pipeline state: a physical node material whose every input the table gives,
 * with only the specular reflection of its physical features, which standard materials' rows set as a standard
 * material reflects. A `MergedMesh` makes it; add nodes of your own to it, such as to its `colorNode`. Shadow passes
 * place vertices by its `castShadowPositionNode`, which a `positionNode` of your own does not change. A clone draws from
 * the same table and baked maps, with the nodes it had when cloned.
 */
export class MergedMaterial extends MeshPhysicalNodeMaterial {
  /** The table's colour times its map, with the map's alpha; vertex colours multiply after, and opacity is `opacityNode`. */
  declare colorNode: Node<"vec4">;

  /** Made by a `MergedMesh`. */
  constructor(
    private readonly table: MaterialTable,
    private readonly state: Record<string, number | boolean>,
    vertexColors: boolean,
    private readonly received: Received,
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
    this.metalnessNode = surface.x.mul(orm.z);
    this.emissiveNode = light.xyz.mul(has("emissiveMap") ? table.texel("emissiveMap").xyz : vec3(1));
    this.roughnessNode = light.w.mul(orm.y);
    this.iorNode = flags.w;
    this.specularColorNode = specular.xyz;
    this.specularIntensityNode = specular.w;
    // three applies the occlusion node to indirect light only.
    const mapped = mix(float(1), orm.x, surface.y);
    this.aoNode = received.ao ? mapped.mul(received.ao) : mapped;
    if (has("normalMap")) this.normalNode = normalMap(table.texel("normalMap").xyz, surface.zw);
    // Materials that cast no shadow collapse to a point in shadow passes; those that receive none ignore shadows.
    this.castShadowPositionNode = positionLocal.mul(flags.y);
    // three calls it with the shadow, which @types/three leaves out.
    this.receivedShadowNode = (shadow?: Node<"float">) => {
      if (!shadow) throw new Error("@drawcall/mesh: three gave no shadow to receive");
      return mix(float(1), shadow, flags.z);
    };
  }

  override setupEnvironment(builder: NodeBuilder): EnvironmentNode | null {
    const environment = super.setupEnvironment(builder);
    const { bent } = this.received;
    return environment && bent ? new SkyEnvironment(environment.envNode, bent) : environment;
  }

  override setupLightingModel(): PhysicalLightingModel {
    const { light, probes } = this.received;
    return light || probes ? new BakedLighting(light, probes) : super.setupLightingModel();
  }

  override setup(builder: NodeBuilder): void {
    invariant(builder);
    super.setup(builder);
  }

  override clone(): this {
    const copy = new MergedMaterial(this.table, this.state, this.vertexColors, this.received).copy(this);
    if (!sameClass(this, copy)) throw new Error("@drawcall/mesh: a subclass of MergedMaterial must clone itself");
    return copy;
  }
}

/** Whether `value` is of exactly `like`'s class. */
const sameClass = <T extends object>(like: T, value: object): value is T => Object.getPrototypeOf(value) === Object.getPrototypeOf(like);

/** Whether `value` is a node of `type` as `builder` builds it. */
function isNodeOf<T extends "vec2" | "vec3" | "float">(value: unknown, type: T, builder: NodeBuilder): value is Node<T> {
  return value instanceof Node && value.getNodeType(builder) === type;
}

/** The node of `type` at `path` in the lighting context `builder` builds in, which @types/three leaves untyped. */
function contextNode<T extends "vec3" | "float">(builder: NodeBuilder, type: T, ...path: string[]): Node<T> {
  let value: unknown = builder.context;
  for (const name of path) value = typeof value === "object" && value !== null ? Reflect.get(value, name) : undefined;
  if (!isNodeOf(value, type, builder)) throw new Error(`@drawcall/mesh: three's lighting context has no ${type} ${path.join(".")}`);
  return value;
}

/**
 * The scene's environment as it lights a surface with baked AO: its reflection as three's, and its light along the
 * bent direction rather than the normal, blurred as widely as the directions the sky's light leaves by spread. Where
 * they spread over the open hemisphere, as on an open surface, that is three's own irradiance; near a window, the sky
 * the window shows, rather than the sky overhead along a floor's normal; and where a source's own ground blocks the
 * environment's below the horizon, the sky alone, as that ground's own light bounces in through the AO.
 */
class SkyEnvironment extends EnvironmentNode {
  constructor(
    envNode: Node | null,
    private readonly bent: Node<"vec3">,
  ) {
    super(envNode);
  }

  override setup(builder: NodeBuilder): ReturnType<EnvironmentNode["setup"]> {
    const lighting: unknown = builder.context;
    const irradiance = contextNode(builder, "vec3", "iblIrradiance");
    // three's own irradiance, along the normal, set aside.
    Reflect.set(Object(lighting), "iblIrradiance", vec3(0).toVar());
    const set = super.setup(builder);
    Reflect.set(Object(lighting), "iblIrradiance", irradiance);
    // The PMREM three made of a texture environment, which it keeps private, or the environment node itself.
    const environment = this.envNode;
    const texture = environment !== null && ("isTextureNode" in environment || "isMaterialReferenceNode" in environment);
    const prefiltered: unknown = texture ? Reflect.get(this, "_pmremNode") : environment;
    if (!isNodeOf(prefiltered, "vec3", builder))
      throw new Error(
        texture
          ? "@drawcall/mesh: three's EnvironmentNode keeps no PMREM as _pmremNode, which baked AO's bent direction samples; use a three version @drawcall/mesh supports"
          : "@drawcall/mesh: three's environment is no node of radiance",
      );
    // The environment blurred by the GGX roughness whose prefiltering lobe, as three's PMREM holds it, spreads as widely
    // as the directions the sky's light leaves by: the mean of its directions as long as theirs, `alike`, 2/3 for the
    // open hemisphere, cosine-weighted, as rough as three's irradiance at 1. A fit within 0.012 of that roughness.
    const alike = this.bent.length();
    const direction = select(alike.greaterThan(1e-3), meshToView.mul(this.bent).transformDirection(cameraWorldMatrix), normalWorld);
    const spread = alike.oneMinus().mul(3).clamp();
    const level = spread.pow(1 / 3).div(float(1.6).sub(spread.pow(1.6).mul(0.6)));
    irradiance.addAssign(
      context(prefiltered, { getUV: () => direction, getTextureLevel: () => level })
        .mul(Math.PI)
        .mul(materialEnvIntensity),
    );
    return set;
  }
}

/**
 * Physical lighting with what was baked: inside a probe's box, the probe's reflection in place of the scene's
 * environment's, after AO, which its capture holds already, its sky's scaled by the scene's light at the fragment,
 * the irradiance of its environment and ambient lights, so that it follows the scene's sky; then the baked light,
 * after AO, which its occlusion is baked into, reflected diffusely as three reflects indirect diffuse light.
 */
class BakedLighting extends PhysicalLightingModel {
  constructor(
    private readonly light: Node<"vec3"> | null,
    private readonly probes: ProbeLighting | null,
  ) {
    super();
  }

  override indirect(builder: NodeBuilder): void {
    const { light, probes } = this;
    const reflected = vec3(0).toVar();
    if (probes) {
      const [radiance, environment, ambient] = ["radiance", "iblIrradiance", "irradiance"].map((name) => contextNode(builder, "vec3", name));
      reflected.assign(probes.lamps.add(probes.sky.mul(environment.add(ambient))));
      radiance.assign(select(probes.inside, vec3(0), radiance));
    }
    super.indirect(builder);
    const { dfg, singleScatteringDielectric, multiScatteringDielectric } = this;
    if (!isNodeOf(dfg, "vec2", builder) || !isNodeOf(singleScatteringDielectric, "vec3", builder) || !isNodeOf(multiScatteringDielectric, "vec3", builder))
      throw new Error("@drawcall/mesh: three's lighting model has no scattering terms");
    if (probes) {
      // three's single scattering of a reflection, of the dielectric's and the metal's colour by metalness.
      const scattered = mix(specularColor, diffuseColor.rgb, metalness).mul(dfg.x).add(specularF90.mul(dfg.y));
      contextNode(builder, "vec3", "reflectedLight", "indirectSpecular").addAssign(select(probes.inside, reflected.mul(scattered), vec3(0)));
    }
    if (light) {
      const diffuse = light.mul(diffuseContribution).mul(singleScatteringDielectric.add(multiScatteringDielectric).oneMinus()).div(Math.PI);
      contextNode(builder, "vec3", "reflectedLight", "indirectDiffuse").addAssign(diffuse);
    }
  }
}

/**
 * The depth a merged material draws, alone, which its draw draws first: one draw has no order three can sort front to
 * back, and with its depth drawn first it shades each pixel once. It reads the merged material's position, side, polygon
 * offset and what it discards by, `maskNode` and `alphaTestNode`, as they are at each compile, so that nodes added to
 * the merged material later move and cut out its depth alike, until one of them is set on the depth material itself,
 * as a copy of it, such as a clone, sets them all. A discard elsewhere, such as in a colour node, it does not see.
 */
export class DepthMaterial extends MeshBasicNodeMaterial {
  /** The changes to its own `version`, which follows the merged material's. */
  private changes = 0;

  constructor(private readonly source: MergedMaterial) {
    super();
    this.colorWrite = false;
    const own = new Map<string, unknown>();
    const read = (name: string, value: () => unknown) =>
      // Its own fields are set once by three's constructors, then read through to the merged material.
      Object.defineProperty(this, name, { enumerable: true, get: () => (own.has(name) ? own.get(name) : value()), set: (set: unknown) => void own.set(name, set) });
    for (const name of ["positionNode", "side", "maskNode", "alphaTestNode", "vertexColors", "polygonOffset", "polygonOffsetFactor", "polygonOffsetUnits"] as const)
      read(name, () => source[name]);
    // Alpha testing reads the colour's alpha; without it, the colour, and any costly shading added to it, would only
    // be computed for nothing.
    read("colorNode", () => (source.alphaTestNode ? source.colorNode : null));
    read("opacityNode", () => (source.alphaTestNode ? source.opacityNode : null));
    Object.defineProperty(this, "version", {
      get: () => source.version + this.changes,
      set: (version: number) => void (this.changes = version - source.version),
    });
  }

  override setup(builder: NodeBuilder): void {
    invariant(builder);
    super.setup(builder);
  }

  override clone(): this {
    const copy = new DepthMaterial(this.source).copy(this);
    if (!sameClass(this, copy)) throw new Error("@drawcall/mesh: a subclass of DepthMaterial must clone itself");
    return copy;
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
