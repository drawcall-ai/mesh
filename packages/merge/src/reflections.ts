import {
  Fn,
  If,
  float,
  int,
  cameraWorldMatrix,
  getParallaxCorrectNormal,
  normalView,
  pmremTexture,
  positionViewDirection,
  positionWorld,
  roughness,
  uniform,
  vec3,
} from "three/tsl";
import {
  Box3,
  CubeCamera,
  CubeRenderTarget,
  HalfFloatType,
  Vector3,
  type Node,
  type Object3D,
  type Renderer,
  type Scene,
  type UniformNode,
} from "three/webgpu";

/** A reflection capture: a room's box, which it is captured at the centre of and projected onto. */
export interface ReflectionCapture {
  /** The room's [min x, y, z, max x, y, z] in the mesh's space. */
  box: [number, number, number, number, number, number];
  /** The cubemap's faces' size in texels, a power of two from 16 to 1024: sharper reflections at more memory. Defaults to 128. */
  resolution?: number;
}

/** A capture as it is drawn: its cubemap, and its box in world space, which uniforms carry. */
interface Capture {
  target: CubeRenderTarget;
  box: number[];
  centre: UniformNode<"vec3", Vector3>;
  size: UniformNode<"vec3", Vector3>;
}

/**
 * The rooms a merged inside reflects: a cubemap captured at the centre of each box, one a frame from the first frame the
 * inside draws in, as the scene stands then, which `update` captures again, such as when the light changes. Each
 * fragment reflects the capture whose box holds it, projected onto that box, so that reflections line up with its
 * walls; a fragment in no box, such as in a doorway between two, reflects the nearest.
 */
export class Reflections {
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

  constructor(
    private readonly room: Object3D,
    captures: ReflectionCapture[],
  ) {
    this.captures = captures.map(({ box, resolution = 128 }, i) => {
      if (!(box.length === 6 && box.every(Number.isFinite) && [0, 1, 2].every((k) => box[k] < box[k + 3])))
        throw new Error(`@drawcall/mesh: reflection ${i}'s box must be [min x, y, z, max x, y, z], each min below its max, got ${JSON.stringify(box)}`);
      if (!(Number.isInteger(Math.log2(resolution)) && resolution >= 16 && resolution <= 1024))
        throw new Error(`@drawcall/mesh: reflection ${i}'s resolution must be a power of two from 16 to 1024, got ${resolution}`);
      return {
        target: new CubeRenderTarget(resolution, { type: HalfFloatType }),
        box,
        centre: uniform(new Vector3()),
        size: uniform(new Vector3()),
      };
    });
    this.pending = this.captures.slice();
    const reflected = roughness.pow(4).mix(positionViewDirection.negate().reflect(normalView), normalView).normalize().transformDirection(cameraWorldMatrix);
    this.radiance = Fn((builder) => {
      this.renderer = builder.renderer;
      const radiance = vec3(0).toVar();
      const [nearest, distance] = [int(0).toVar(), float(1e30).toVar()];
      this.captures.forEach(({ centre, size }, i) => {
        const outside = positionWorld.sub(centre).abs().sub(size.mul(0.5)).max(0).length();
        If(outside.lessThan(distance), () => {
          distance.assign(outside);
          nearest.assign(i);
        });
      });
      this.captures.forEach(({ target, centre, size }, i) =>
        If(nearest.equal(i), () => {
          radiance.assign(pmremTexture(target.texture, getParallaxCorrectNormal(reflected, size, centre), roughness));
        }),
      );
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

  /** Capture `capture`'s room as `scene` stands now, with `renderer`, at its box's centre. */
  private capture({ target, box, centre, size }: Capture, renderer: Renderer, scene: Scene): void {
    this.room.updateWorldMatrix(true, true);
    const world = new Box3().setFromArray(box).applyMatrix4(this.room.matrixWorld);
    world.getCenter(centre.value);
    world.getSize(size.value);
    // Its near and far planes by the room's size, whatever the scene's units.
    const across = size.value.length();
    const camera = new CubeCamera(across / 200, across * 200, target);
    camera.position.copy(centre.value);
    camera.update(renderer, scene);
    target.texture.needsPMREMUpdate = true;
  }

  dispose(): void {
    for (const { target } of this.captures) target.dispose();
  }
}
