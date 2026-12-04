import { context, renderOutput, vec4 } from "three/tsl";
import {
  ColorManagement,
  Group,
  MathUtils,
  NoToneMapping,
  PerspectiveCamera,
  Scene,
  Vector3,
  type ContextNode,
  type Node,
  type NodeBuilder,
  type Object3D,
  type WebGPURenderer,
} from "three/webgpu";

/** The display rate a session asks for, the Quest's lowest. */
const FRAME_RATE = 72;
/**
 * The share of the session's recommended resolution, along each axis, that each eye draws at: on a Quest 3, 1344 ×
 * 1408 pixels instead of 1680 × 1760, softer, at two thirds of the pixels' cost.
 */
const SCALE = 0.8;

/** What this file uses of XRGPUBinding, which no typings declare. */
declare const XRGPUBinding: { prototype: { createProjectionLayer(init: XRProjectionLayerInit): XRProjectionLayer } };

/**
 * Immersive VR in a browser whose WebXR renders with WebGPU, as a Meta Quest's does. The wearer's head starts where the
 * page's camera is, facing its heading. Each material exposes and tone maps its own output, as three's
 * DirectRenderPipeline does, so that an eye's view takes no pass over its pixels after the scene's: none of the page's
 * post-processing. The view stays empty until every pipeline the scene needs for the session's target is compiled,
 * rather than freezing at its first frame while they compile one by one; which is why the renderer's context is swapped
 * here for the session, as the pipeline swaps its own only while it renders, and compileAsync needs it too.
 */
export class Headset {
  /** The wearer's eyes, which three moves with their head inside the rig while presenting. */
  readonly camera = new PerspectiveCamera();
  /** Where the page's camera was when the session started, turned to its heading. */
  private readonly rig = new Group().add(this.camera);
  private readonly empty = new Scene();
  /** The renderer's context while presenting, which exposes and tone maps each material's output. */
  private readonly toneMapped: ContextNode<unknown>;
  /** Whether a session is asked for or running, beside which another request would fail. */
  private active = false;
  /** The running session's pipelines. */
  private pipelines: "compiling" | "ready" | null = null;

  private constructor(
    private readonly renderer: WebGPURenderer,
    private readonly xr: XRSystem,
    exposure: Node<"vec3">,
    private readonly failed: (error: unknown) => void,
  ) {
    const { toneMapping, outputColorSpace } = renderer;
    this.toneMapped = context(renderer.contextNode, {
      getOutput: (color: Node<"vec4">, builder: NodeBuilder) => {
        if (!builder.renderer.isOutputTarget) return color;
        const node = renderOutput(vec4(color.rgb.mul(exposure), color.a), toneMapping, outputColorSpace);
        node.premultipliedAlpha = builder.material.premultipliedAlpha;
        return node;
      },
    });
    // The head's pose from where it is when the session starts, rather than above the floor.
    renderer.xr.setReferenceSpaceType("local");
  }

  /**
   * A headset for `renderer`, with its tone mapping, output colour space and context as they are now, or null where
   * the browser has no immersive VR with WebGPU. `exposure` scales the scene's light; `failed` hears of an error in a
   * running session: its frame rate refused, or the scene failing to compile for it, which ends it.
   */
  static async find(renderer: WebGPURenderer, exposure: Node<"vec3">, failed: (error: unknown) => void): Promise<Headset | null> {
    const xr = navigator.xr;
    if (!("XRGPUBinding" in globalThis) || !xr) return null;
    // It rejects where the page may not use WebXR, as in a frame without xr-spatial-tracking: no headset there either.
    const supported = await xr.isSessionSupported("immersive-vr").catch(() => false);
    return supported ? new Headset(renderer, xr, exposure, failed) : null;
  }

  get presenting(): boolean {
    return this.renderer.xr.isPresenting;
  }

  /** Puts the head where `camera` is, turned to its heading, until the session ends; call it from a user gesture. */
  async enter(camera: PerspectiveCamera): Promise<void> {
    if (this.active) return;
    this.active = true;
    const session = await this.xr.requestSession("immersive-vr", { requiredFeatures: ["webgpu"] }).catch((error: unknown) => {
      this.active = false;
      throw error;
    });
    session.addEventListener("end", () => {
      this.active = false;
      this.pipelines = null;
    });
    const { rig, renderer } = this;
    // three makes the session's projection layer without a scale factor: while it does, layers are made at SCALE.
    const { prototype } = XRGPUBinding;
    const create = prototype.createProjectionLayer;
    try {
      prototype.createProjectionLayer = function (init) {
        return create.call(this, { ...init, scaleFactor: SCALE });
      };
      await renderer.xr.setSession(session);
    } catch (error) {
      // Unless it already has, as when the wearer leaves before it starts.
      if (this.active) await session.end();
      throw error;
    } finally {
      prototype.createProjectionLayer = create;
    }
    // Ended already, its frames never to come.
    if (!this.active) return;
    // The head's camera from the page's, before the session's first frame, which comes after this continuation.
    this.camera.copy(camera, false);
    rig.position.copy(camera.position);
    // Its heading alone: the head's pitch is the wearer's.
    const forward = camera.getWorldDirection(new Vector3()).setY(0).normalize();
    rig.quaternion.setFromUnitVectors(new Vector3(0, 0, -1), forward);
    rig.updateMatrixWorld();
    const { contextNode, toneMapping, outputColorSpace } = renderer;
    renderer.contextNode = this.toneMapped;
    renderer.toneMapping = NoToneMapping;
    renderer.outputColorSpace = ColorManagement.workingColorSpace;
    session.addEventListener("end", () => Object.assign(renderer, { contextNode, toneMapping, outputColorSpace }));
    // The layer's fixed foveation at its most, which three applies to a WebGPU layer only when set once the session has
    // started: the edges of each eye's view, which the lenses blur anyway, shade at a fraction of the rate.
    renderer.xr.setFoveation(1);
    // Once its frames run, which the change waits for.
    if (session.supportedFrameRates?.includes(FRAME_RATE)) session.updateTargetFrameRate(FRAME_RATE).catch(this.failed);
  }

  /** Draws `scene` in the session's frame once the pipelines of all of it are compiled. */
  render(scene: Scene): void {
    const { renderer } = this;
    if (!this.pipelines) {
      this.pipelines = "compiling";
      const session = renderer.xr.getSession();
      // All of the scene, rather than what the head first sees, which alone compileAsync would take: it gathers what to
      // compile before it first waits.
      const culled: Object3D[] = [];
      scene.traverse((object) => {
        if (object.frustumCulled) culled.push(object);
        object.frustumCulled = false;
      });
      // A compile that settles after its session ended answers to none.
      renderer.compileAsync(scene, this.camera).then(
        () => {
          if (renderer.xr.getSession() === session) this.pipelines = "ready";
        },
        (error) => {
          if (renderer.xr.getSession() !== session) return;
          this.failed(error);
          session?.end().catch(this.failed);
        },
      );
      for (const object of culled) object.frustumCulled = true;
    }
    renderer.render(this.pipelines === "ready" ? scene : this.empty, this.camera);
    // Three gives the head's camera the left eye's projection and keeps the page's aspect: a centred view that holds both
    // eyes' instead, from the tangents of their edges, for what fits itself to the camera's field of view and aspect,
    // such as shadow cascades. The next frame's render gives the camera its projection again.
    let [x, y] = [0, 0];
    for (const {
      projectionMatrix: { elements: e },
    } of renderer.xr.getCamera().cameras) {
      x = Math.max(x, Math.abs((e[8] - 1) / e[0]), (e[8] + 1) / e[0]);
      y = Math.max(y, Math.abs((e[9] - 1) / e[5]), (e[9] + 1) / e[5]);
    }
    this.camera.fov = 2 * Math.atan(y) * MathUtils.RAD2DEG;
    this.camera.aspect = x / y;
  }
}
