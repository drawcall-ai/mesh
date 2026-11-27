import { cameraWorldMatrix, getParallaxCorrectNormal, normalView, pmremTexture, positionViewDirection, roughness, uniform } from "three/tsl";
import {
  Box3,
  CubeCamera,
  CubeRenderTarget,
  HalfFloatType,
  Vector3,
  type Node,
  type Object3D,
  type UniformNode,
  type Renderer,
  type Scene,
} from "three/webgpu";

/** How a merged interior reflects its room: a cubemap captured inside it. */
export interface ReflectionData {
  /** The cubemap's faces' size in texels. */
  resolution: number;
  /** Where it is captured, in the mesh's space; null for the centre of its bounds. */
  position: number[] | null;
  /**
   * The box reflections are projected onto, lining up with its walls, in the mesh's space as min x, y, z then max; true
   * for the interior's bounds, false for none: reflections as if the room were far away.
   */
  box: number[] | boolean;
}

/**
 * The room a merged interior reflects: a cubemap captured inside it once the first frame it draws in is done, as the
 * scene stands then, which `update` captures again, such as when the light outside changes.
 */
export class Reflections {
  /** Where the cubemap is captured, in world space. */
  readonly position: Vector3 = new Vector3();
  /** The box reflections are projected onto, in world space. */
  readonly bounds: Box3 = new Box3();
  /** How bright reflections are, 1 as captured. */
  readonly intensity: UniformNode<"float"> = uniform(1);
  /** The radiance reflected at each fragment, along its reflection as three bends it toward the normal with roughness. */
  readonly radiance: Node<"vec3">;
  private readonly target: CubeRenderTarget;
  private readonly camera: CubeCamera;
  private readonly centre = uniform(new Vector3());
  private readonly size = uniform(new Vector3());
  private captured = false;

  constructor(
    private readonly room: Object3D,
    private readonly data: ReflectionData,
  ) {
    this.target = new CubeRenderTarget(data.resolution, { type: HalfFloatType });
    this.camera = new CubeCamera(0.05, 1000, this.target);
    const reflected = roughness.pow(4).mix(positionViewDirection.negate().reflect(normalView), normalView).normalize().transformDirection(cameraWorldMatrix);
    const direction = data.box !== false ? getParallaxCorrectNormal(reflected, this.size, this.centre) : reflected;
    this.radiance = pmremTexture(this.target.texture, direction, roughness).mul(this.intensity);
  }

  /** Capture the room from `position` as `scene` stands now. */
  update(renderer: Renderer, scene: Scene): void {
    this.captured = true;
    this.room.updateWorldMatrix(true, true);
    const { box } = this.data;
    if (Array.isArray(box)) this.bounds.setFromArray(box).applyMatrix4(this.room.matrixWorld);
    else this.bounds.setFromObject(this.room);
    this.bounds.getCenter(this.centre.value);
    this.bounds.getSize(this.size.value);
    if (this.data.position) this.position.fromArray(this.data.position).applyMatrix4(this.room.matrixWorld);
    else this.position.copy(this.centre.value);
    this.camera.position.copy(this.position);
    this.camera.update(renderer, scene);
    this.target.texture.needsPMREMUpdate = true;
  }

  /** Capture once the first frame `mesh` draws in is done, unless captured before: a render cannot run inside another. */
  watch(mesh: Object3D): void {
    mesh.onBeforeRender = (renderer, scene) => {
      if (this.captured) return;
      this.captured = true;
      queueMicrotask(() => this.update(renderer as unknown as Renderer, scene));
    };
  }

  dispose(): void {
    this.target.dispose();
  }
}
