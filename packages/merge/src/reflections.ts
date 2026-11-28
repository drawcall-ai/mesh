import { deviceOf } from "@drawcall/bindless";
import {
  Fn,
  If,
  float,
  int,
  cameraWorldMatrix,
  min,
  normalView,
  positionViewDirection,
  positionWorld,
  roughness,
  texture,
  uniform,
  vec2,
  vec3,
} from "three/tsl";
import {
  Box3,
  CubeCamera,
  CubeRenderTarget,
  ExternalTexture,
  HalfFloatType,
  PMREMGenerator,
  Vector3,
  type Node,
  type Object3D,
  type Renderer,
  type RenderTarget,
  type Scene,
  type Texture,
  type TextureNode,
  type UniformNode,
} from "three/webgpu";

/** A reflection capture: a room's box, which it is projected onto, and where in it it is captured. */
export interface ReflectionCapture {
  /** The room's [min x, y, z, max x, y, z] in the mesh's space. */
  box: [number, number, number, number, number, number];
  /**
   * Where in the box the cubemap is captured, in the mesh's space, such as at eye height away from lamps, whose light
   * up close would show in every reflection of the room. Defaults to the box's centre.
   */
  position?: [number, number, number];
}

/** How every capture of a mesh is made. */
export interface ReflectionOptions {
  /** The cubemaps' faces' size in texels, a power of two from 16 to 1024: sharper reflections at more memory. Defaults to 128. */
  resolution?: number;
}

/** A capture as it is drawn: its cubemap, its layers in the shared array, and its box and position in world space, which uniforms carry. */
interface Capture {
  target: CubeRenderTarget;
  /** Its first layer in the array of every capture's prefiltered faces. */
  layer: number;
  box: number[];
  position: number[];
  centre: UniformNode<"vec3", Vector3>;
  size: UniformNode<"vec3", Vector3>;
  at: UniformNode<"vec3", Vector3>;
}

/** Reflections made so far, which number each set: materials compile again for a new one. */
let made = 0;

/**
 * The rooms a merged inside reflects: a cubemap captured in each box, one a frame from the first frame the
 * inside draws in, as the scene stands then, which `update` captures again, such as when the light changes. Each
 * fragment reflects the capture whose box holds it, projected onto that box, so that reflections line up with its
 * walls; a fragment in no box, such as in a doorway between two, reflects the nearest. Every capture is prefiltered
 * by roughness and copied into one texture array, six faces a room, so that a shader binds one texture and sampler
 * however many rooms there are, within the 16 a device without resource tables allows.
 */
export class Reflections {
  /** Which set of reflections of its mesh this is. */
  readonly id: number = ++made;
  /** How bright reflections are, 1 as captured. */
  readonly intensity: UniformNode<"float", number> = uniform(1);
  /** The radiance reflected at each fragment, along its reflection as three bends it toward the normal with roughness. */
  readonly radiance: Node<"vec3">;
  private readonly captures: Capture[];
  /** The captures still to make, one a frame. */
  private pending: Capture[];
  /** The renderer the inside's materials compiled with, which captures with it. */
  private renderer: Renderer | null = null;
  private capturing = false;
  /** Every capture's prefiltered faces, in WebGPU's cube face order, as the shader samples them. */
  private readonly faces: TextureNode;
  /** The GPU texture array the faces are in, made with the materials and again at the first capture's size. */
  private facesGPU: GPUTexture | null = null;
  /** The last mip level of the faces, which the roughest reflections read. */
  private readonly maxLod = uniform(0);
  private generator: PMREMGenerator | null = null;
  /** The last capture prefiltered by roughness, a mip level a roughness, copied into its faces. */
  private prefiltered: RenderTarget | null = null;

  constructor(
    private readonly room: Object3D,
    captures: ReflectionCapture[],
    { resolution = 128 }: ReflectionOptions = {},
  ) {
    if (!(Number.isInteger(Math.log2(resolution)) && resolution >= 16 && resolution <= 1024))
      throw new Error(`@drawcall/mesh: reflections' resolution must be a power of two from 16 to 1024, got ${resolution}`);
    if (captures.length === 0) throw new Error("@drawcall/mesh: reflect needs a capture for at least one room");
    this.captures = captures.map(({ box, position = [0, 1, 2].map((k) => (box[k] + box[k + 3]) / 2) }, i) => {
      if (!(box.length === 6 && box.every(Number.isFinite) && [0, 1, 2].every((k) => box[k] < box[k + 3])))
        throw new Error(`@drawcall/mesh: reflection ${i}'s box must be [min x, y, z, max x, y, z], each min below its max, got ${JSON.stringify(box)}`);
      if (!(position.length === 3 && position.every((v, k) => v >= box[k] && v <= box[k + 3])))
        throw new Error(`@drawcall/mesh: reflection ${i}'s position must be [x, y, z] in its box, got ${JSON.stringify(position)}`);
      return {
        target: new CubeRenderTarget(resolution, { type: HalfFloatType }),
        layer: 6 * i,
        box,
        position,
        centre: uniform(new Vector3()),
        size: uniform(new Vector3()),
        at: uniform(new Vector3()),
      };
    });
    this.pending = this.captures.slice();
    this.faces = texture(new ExternalTexture());
    const reflected = roughness.pow(4).mix(positionViewDirection.negate().reflect(normalView), normalView).normalize().transformDirection(cameraWorldMatrix);
    this.radiance = Fn((builder) => {
      this.renderer = builder.renderer;
      // Until the first capture, faces of nothing, as dark as an empty cubemap.
      if (!this.facesGPU) this.setFaces(1, 1);
      const [nearest, distance] = [int(0).toVar(), float(1e30).toVar()];
      this.captures.forEach(({ centre, size }, i) => {
        const outside = positionWorld.sub(centre).abs().sub(size.mul(0.5)).max(0).length();
        If(outside.lessThan(distance), () => {
          distance.assign(outside);
          nearest.assign(i);
        });
      });
      // Where the reflection leaves the nearest box, through the nearest of the walls it heads for, seen from where the
      // cubemap was captured; three's cubemaps mirror x on WebGPU.
      const seen = vec3(0).toVar();
      this.captures.forEach(({ centre, size, at }, i) => {
        const [low, high] = [centre.sub(size.mul(0.5)), centre.add(size.mul(0.5))];
        const exits = low.sub(positionWorld).div(reflected).max(high.sub(positionWorld).div(reflected));
        If(nearest.equal(i), () => void seen.assign(positionWorld.add(reflected.mul(min(exits.x, exits.y, exits.z))).sub(at)));
      });
      const direction = vec3(seen.x.negate(), seen.yz);
      // The cube face the direction points at and where on it, as WebGPU picks them for a cube texture.
      const a = direction.abs();
      const face = float(0).toVar();
      const st = vec2(0).toVar();
      If(a.x.greaterThanEqual(a.y).and(a.x.greaterThanEqual(a.z)), () => {
        face.assign(direction.x.greaterThan(0).select(0, 1));
        st.assign(vec2(direction.z.negate().mul(direction.x.sign()), direction.y.negate()).div(a.x));
      })
        .ElseIf(a.y.greaterThanEqual(a.z), () => {
          face.assign(direction.y.greaterThan(0).select(2, 3));
          st.assign(vec2(direction.x, direction.z.mul(direction.y.sign())).div(a.y));
        })
        .Else(() => {
          face.assign(direction.z.greaterThan(0).select(4, 5));
          st.assign(vec2(direction.x.mul(direction.z.sign()), direction.y.negate()).div(a.z));
        });
      // The mip level three prefilters for the roughness.
      const r = roughness.clamp();
      const level = this.maxLod.mul(r).mul(float(2).sub(r));
      const radiance = this.faces.sample(st.mul(0.5).add(0.5)).depth(nearest.mul(6).toFloat().add(face)).level(level).rgb;
      return radiance.mul(this.intensity);
    })();
  }

  /** Capture every room again, one a frame from the next frame the inside draws in. */
  update(): void {
    this.pending = this.captures.slice();
  }

  /** Capture a room still to capture once each frame `mesh` draws in is done: a render cannot run inside another. */
  watch(mesh: Object3D): void {
    mesh.onBeforeRender = (_, scene) => {
      const { renderer } = this;
      if (!renderer || this.capturing) return;
      const capture = this.pending.shift();
      if (!capture) return;
      this.capturing = true;
      queueMicrotask(() => {
        this.capture(capture, renderer, scene);
        this.capturing = false;
      });
    };
  }

  /** Capture `capture`'s room as `scene` stands now, with `renderer`, at its position, prefiltered into its faces. */
  private capture({ target, layer, box, position, centre, size, at }: Capture, renderer: Renderer, scene: Scene): void {
    this.room.updateWorldMatrix(true, true);
    const world = new Box3().setFromArray(box).applyMatrix4(this.room.matrixWorld);
    world.getCenter(centre.value);
    world.getSize(size.value);
    at.value.fromArray(position).applyMatrix4(this.room.matrixWorld);
    // Its near and far planes by the room's size, whatever the scene's units.
    const across = size.value.length();
    const camera = new CubeCamera(across / 200, across * 200, target);
    camera.position.copy(at.value);
    // The room as lit, without the reflections of the last capture, which would otherwise outlast a change of light.
    const intensity = this.intensity.value;
    this.intensity.value = 0;
    camera.update(renderer, scene);
    this.intensity.value = intensity;
    this.generator ??= new PMREMGenerator(renderer);
    this.prefiltered?.dispose();
    this.prefiltered = this.generator.fromCubemap(target.texture);
    const source = gpuTextureOf(renderer, this.prefiltered.texture);
    if (this.facesGPU?.width !== source.width || this.facesGPU.mipLevelCount !== source.mipLevelCount) this.setFaces(source.width, source.mipLevelCount);
    const faces = this.facesGPU;
    if (!faces) throw new Error("@drawcall/mesh: reflections have no faces to copy into");
    const encoder = deviceOf(renderer).createCommandEncoder({ label: "@drawcall/mesh reflection" });
    for (let level = 0; level < source.mipLevelCount; level++) {
      const side = Math.max(1, source.width >> level);
      encoder.copyTextureToTexture(
        { texture: source, mipLevel: level },
        { texture: faces, mipLevel: level, origin: { x: 0, y: 0, z: layer } },
        { width: side, height: side, depthOrArrayLayers: 6 },
      );
    }
    deviceOf(renderer).queue.submit([encoder.finish()]);
  }

  /** Put the faces in a new texture array, `side` texels square with `levels` mip levels, which the shader samples. */
  private setFaces(side: number, levels: number): void {
    const renderer = this.renderer;
    if (!renderer) throw new Error("@drawcall/mesh: reflections need the renderer their materials compiled with");
    this.facesGPU?.destroy();
    this.facesGPU = deviceOf(renderer).createTexture({
      label: "@drawcall/mesh reflections",
      format: "rgba16float",
      size: { width: side, height: side, depthOrArrayLayers: 6 * this.captures.length },
      mipLevelCount: levels,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.faces.value.dispose();
    const wrapper = new ExternalTexture(this.facesGPU);
    wrapper.isArrayTexture = true;
    this.faces.value = wrapper;
    this.maxLod.value = levels - 1;
  }

  dispose(): void {
    for (const { target } of this.captures) target.dispose();
    this.prefiltered?.dispose();
    this.generator?.dispose();
    this.facesGPU?.destroy();
    this.faces.value.dispose();
  }
}

/** The GPU texture three rendered `texture` into, which its backend's types leave out. */
function gpuTextureOf(renderer: Renderer, texture: Texture): GPUTexture {
  const data: unknown = Reflect.apply(Reflect.get(renderer.backend, "get"), renderer.backend, [texture]);
  const gpu: unknown = typeof data === "object" && data !== null ? Reflect.get(data, "texture") : undefined;
  if (!isTexture(gpu)) throw new Error("@drawcall/mesh: three rendered a reflection into no GPU texture");
  return gpu;
}

const isTexture = (value: unknown): value is GPUTexture => typeof value === "object" && value !== null && "createView" in value && "mipLevelCount" in value;
