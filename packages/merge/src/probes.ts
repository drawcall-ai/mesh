import { deviceOf } from "@drawcall/bindless";
import {
  Fn,
  If,
  Loop,
  float,
  int,
  min,
  normalView,
  positionGeometry,
  positionViewDirection,
  renderGroup,
  roughness,
  texture,
  uniform,
  uniformArray,
  vec2,
  vec3,
} from "three/tsl";
import { Box3, ExternalTexture, Object3D, Vector3, Vector4, type Node, type TextureNode, type UniformArrayNode } from "three/webgpu";
import type { Probes } from "./data.ts";
import { meshToView } from "./material.ts";

/**
 * A reflection probe in a merge's source: a room's own environment, baked into a cubemap captured from the probe's
 * position, as the merged mesh stands lit by its baked light. Triangles of the merged mesh inside its `box` reflect it,
 * projected onto the box so that reflections line up with the room's walls, rather than the scene's environment, which
 * lights the triangles in no probe's box. It stands at the box's centre until moved: capture a room at eye height, away
 * from its lamps, whose light up close would show in every reflection of it.
 */
export class ReflectionProbe extends Object3D {
  readonly isReflectionProbe = true;
  override type = "ReflectionProbe";

  /** `box`, in the space of the probe's parent, holds the surfaces it lights, such as a room's walls, floor and ceiling. */
  constructor(readonly box: Box3 = new Box3()) {
    super();
    if (!box.isEmpty()) box.getCenter(this.position);
  }

  override copy(source: this, recursive?: boolean): this {
    super.copy(source, recursive);
    this.box.copy(source.box);
    return this;
  }
}

/** Probes with their cubemaps. */
type CapturedProbes = Probes & { faces: NonNullable<Probes["faces"]> };

/**
 * How a fragment takes the probes' light: the radiance its triangle's probe reflects at it, along its reflection as
 * three bends it toward the normal with roughness, that of the baked light and that of a sky of irradiance 1, which
 * scales by the scene's.
 */
export interface ProbeLighting {
  /** Whether the fragment's triangle took a probe, from one of its vertices in or near the probe's box. */
  inside: Node<"bool">;
  lamps: Node<"vec3">;
  sky: Node<"vec3">;
}

/**
 * How far past its box a vertex still takes a probe, as a share of the box's smallest side: the walls, floor and
 * ceiling of a room lie on its box, and its windows' frames and glass in the wall's thickness beyond it.
 */
const MARGIN = 0.25;

/**
 * The baked reflection probes of a merged mesh, as its materials light by them: each triangle inside a probe's box
 * reflects the probe's prefiltered cubemaps, along its view projected onto the box, so that reflections line up with
 * its walls. Every probe's faces are one texture array, twelve layers a probe, so that a shader binds one texture and
 * sampler however many probes there are, within the 16 a device without resource tables allows; their boxes are one
 * uniform array, which a shader loops over, so that its size does not depend on the number of probes, and merged meshes
 * with as many probes share their shaders. Positions and directions are in the merged mesh's space, as baked, so that
 * the mesh may move as a whole or be drawn as copies.
 */
export class ProbeSet {
  private readonly faces: TextureNode = texture(new ExternalTexture());
  /**
   * Per probe three vec4s: its box's low corner and margin, its high corner and the levels three's prefiltering makes,
   * and where it captured from and the levels skipped of those, the last two the same for every probe.
   */
  private readonly probes: UniformArrayNode<"vec4">;
  private readonly count: number;
  /** The faces' size in texels. */
  private readonly size: number;
  /** The faces' texels, until uploaded. */
  private levels: Uint16Array<ArrayBuffer>[][] | null;
  private gpu: GPUTexture | null = null;

  constructor({ boxes, positions, faces: { size, skip, lods, levels } }: CapturedProbes) {
    this.count = boxes.length;
    this.probes = uniformArray(
      boxes.flatMap((box, i) => [
        new Vector4(box[0], box[1], box[2], MARGIN * Math.min(box[3] - box[0], box[4] - box[1], box[5] - box[2])),
        new Vector4(box[3], box[4], box[5], lods),
        new Vector4(...positions[i], skip),
      ]),
      "vec4",
    );
    // One buffer per shader stage that every draw of the set binds, written once a render rather than for each draw.
    this.probes.setGroup(renderGroup);
    this.size = size;
    this.levels = levels;
  }

  /**
   * How the probes light the fragments of a batch drawn from `origin`, the place its positions are relative to, which
   * its shader reads as a uniform, so that batches alike in all else share their shaders.
   */
  lighting(origin: number[]): ProbeLighting {
    const { probes } = this;
    // Where the point is in the merged mesh, from its geometry, which a placement of the mesh or of its copies leaves.
    const position = positionGeometry.add(uniform(new Vector3().fromArray(origin)));
    // The probe of the box nearest the vertex, if within its margin, or -1: a box that holds it is 0 away, and a window
    // between two rooms takes the nearer's. Searched per vertex, as per fragment it costs more than the rest of the
    // probe's lighting: a triangle takes one of its vertices' probe, unblended.
    const probe = Fn(() => {
      const found = int(-1).toVar();
      const nearest = float(1e30).toVar();
      Loop(this.count, ({ i }) => {
        const [lower, upper] = [0, 1].map((k) => probes.element(i.mul(3).add(k)));
        const away = lower.xyz.sub(position).max(position.sub(upper.xyz)).max(0).length();
        If(away.lessThanEqual(lower.w).and(away.lessThan(nearest)), () => {
          found.assign(i);
          nearest.assign(away);
        });
      });
      return found;
    })().toVarying();
    const inside = probe.greaterThanEqual(0);
    // The probe's place in the arrays, the first's outside every box, whose light `inside` leaves out.
    const slot = inside.select(probe, int(0));
    const [lower, upper, capture] = [0, 1, 2].map((k) => probes.element(slot.mul(3).add(k)));
    const [low, high, from] = [lower.xyz, upper.xyz, capture.xyz];
    const reflected = meshToView
      .transpose()
      .mul(roughness.pow(4).mix(positionViewDirection.negate().reflect(normalView), normalView))
      .normalize();
    // Where the reflection leaves its probe's box, seen from where the probe captured.
    const exits = low.sub(position).div(reflected).max(high.sub(position).div(reflected));
    const seen = position.add(reflected.mul(min(exits.x, exits.y, exits.z).max(0))).sub(from);
    // The prefiltered level three reads for the roughness, of those stored.
    const r = roughness.clamp();
    const level = upper.w.mul(r).mul(float(2).sub(r)).sub(capture.w).max(0);
    const face = cubeFace(seen);
    const sample = (first: number) =>
      Fn((builder) => {
        this.upload(deviceOf(builder.renderer));
        return this.faces.sample(face.xy).depth(slot.mul(12).add(first).toFloat().add(face.z)).level(level).rgb;
      })();
    return { inside, lamps: sample(0), sky: sample(6) };
  }

  /** Upload every probe's faces into one texture array on `device`, once, at the first compile, and free their texels. */
  private upload(device: GPUDevice): void {
    const { levels, size } = this;
    if (!levels) return;
    const gpu = (this.gpu = device.createTexture({
      label: "@drawcall/mesh reflection probes",
      format: "rgba16float",
      size: { width: size, height: size, depthOrArrayLayers: 12 * this.count },
      mipLevelCount: levels[0].length,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    }));
    levels.forEach((chain, p) =>
      chain.forEach((data, level) => {
        const side = Math.max(1, size >> level);
        device.queue.writeTexture(
          { texture: gpu, mipLevel: level, origin: { x: 0, y: 0, z: 12 * p } },
          data,
          { bytesPerRow: side * 8, rowsPerImage: side },
          { width: side, height: side, depthOrArrayLayers: 12 },
        );
      }),
    );
    this.levels = null;
    const wrapper = new ExternalTexture(gpu);
    wrapper.isArrayTexture = true;
    this.faces.value = wrapper;
  }

  dispose(): void {
    this.gpu?.destroy();
    this.faces.value.dispose();
  }
}

/**
 * Where on a cube face `direction` points, from 0 to 1, and which face, as WebGPU picks them for a cube texture, of a
 * cubemap three captured, which mirrors x on WebGPU.
 */
const cubeFace = (direction: Node<"vec3">): Node<"vec3"> =>
  Fn(() => {
    const d = vec3(direction.x.negate(), direction.yz);
    const a = d.abs();
    const face = float(0).toVar();
    const st = vec2(0).toVar();
    If(a.x.greaterThanEqual(a.y).and(a.x.greaterThanEqual(a.z)), () => {
      face.assign(d.x.greaterThan(0).select(0, 1));
      st.assign(vec2(d.z.negate().mul(d.x.sign()), d.y.negate()).div(a.x));
    })
      .ElseIf(a.y.greaterThanEqual(a.z), () => {
        face.assign(d.y.greaterThan(0).select(2, 3));
        st.assign(vec2(d.x, d.z.mul(d.y.sign())).div(a.y));
      })
      .Else(() => {
        face.assign(d.z.greaterThan(0).select(4, 5));
        st.assign(vec2(d.x.mul(d.z.sign()), d.y.negate()).div(a.z));
      });
    return vec3(st.mul(0.5).add(0.5), face);
  })();
