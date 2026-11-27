import {
  Fn,
  If,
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

/** How a merged interior reflects its rooms: cubemaps captured at the centres of boxes, each projected onto its box. */
export interface ReflectionData {
  /** Each capture's box in the mesh's space, min x, y, z then max, or null for the interior's bounds, and its faces' size in texels. */
  captures: { box: number[] | null; resolution: number }[];
}

/** A capture as it is drawn: its cubemap, and its box in world space, which uniforms carry. */
interface Capture {
  target: CubeRenderTarget;
  box: number[] | null;
  centre: UniformNode<"vec3", Vector3>;
  size: UniformNode<"vec3", Vector3>;
}

/**
 * The rooms a merged interior reflects: a cubemap captured at the centre of each box once the first frame the interior
 * draws in is done, as the scene stands then, which `update` captures again, such as when the light outside changes.
 * Each fragment reflects the capture whose box holds it, or the nearest box, projected onto that box, so that
 * reflections line up with its walls.
 */
export class Reflections {
  /** How bright reflections are, 1 as captured. */
  readonly intensity: UniformNode<"float", number> = uniform(1);
  /** The radiance reflected at each fragment, along its reflection as three bends it toward the normal with roughness. */
  readonly radiance: Node<"vec3">;
  private readonly captures: Capture[];
  /** The renderer the interior's materials compiled with, which captures with it. */
  private renderer: Renderer | null = null;
  private captured = false;

  constructor(
    private readonly room: Object3D,
    { captures }: ReflectionData,
  ) {
    this.captures = captures.map(({ box, resolution }) => ({
      target: new CubeRenderTarget(resolution, { type: HalfFloatType }),
      box,
      centre: uniform(new Vector3()),
      size: uniform(new Vector3()),
    }));
    const reflected = roughness.pow(4).mix(positionViewDirection.negate().reflect(normalView), normalView).normalize().transformDirection(cameraWorldMatrix);
    const sample = ({ target, centre, size }: Capture) => pmremTexture(target.texture, getParallaxCorrectNormal(reflected, size, centre), roughness);
    const away = ({ centre, size }: Capture) => positionWorld.sub(centre).abs().sub(size.mul(0.5)).max(0).length();
    this.radiance = Fn((builder) => {
      this.renderer = builder.renderer;
      const [first, ...rest] = this.captures;
      const radiance = vec3(sample(first)).toVar();
      const nearest = away(first).toVar();
      for (const capture of rest)
        If(away(capture).lessThan(nearest), () => {
          nearest.assign(away(capture));
          radiance.assign(sample(capture));
        });
      return radiance.mul(this.intensity);
    })();
  }

  /** Capture each room as `scene` stands now, with `renderer`, at its box's centre. */
  update(renderer: Renderer, scene: Scene): void {
    this.captured = true;
    this.room.updateWorldMatrix(true, true);
    const bounds = new Box3().setFromObject(this.room);
    for (const { target, box, centre, size } of this.captures) {
      const world = box ? new Box3().setFromArray(box).applyMatrix4(this.room.matrixWorld) : bounds;
      world.getCenter(centre.value);
      world.getSize(size.value);
      const camera = new CubeCamera(0.05, 1000, target);
      camera.position.copy(centre.value);
      camera.update(renderer, scene);
      target.texture.needsPMREMUpdate = true;
    }
  }

  /** Capture once the first frame `mesh` draws in is done, unless captured before: a render cannot run inside another. */
  watch(mesh: Object3D): void {
    mesh.onBeforeRender = (_, scene) => {
      const { renderer } = this;
      if (this.captured || !renderer) return;
      this.captured = true;
      queueMicrotask(() => this.update(renderer, scene));
    };
  }

  dispose(): void {
    for (const { target } of this.captures) target.dispose();
  }
}
