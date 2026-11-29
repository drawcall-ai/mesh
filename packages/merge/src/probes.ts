import { deviceOf } from "@drawcall/bindless";
import {
  Fn,
  If,
  bool,
  float,
  int,
  min,
  normalView,
  positionGeometry,
  positionViewDirection,
  roughness,
  texture,
  vec2,
  vec3,
} from "three/tsl";
import { Box3, ExternalTexture, Object3D, type Node, type TextureNode } from "three/webgpu";
import type { Probes } from "./data.ts";
import { meshToView } from "./material.ts";

/**
 * A reflection probe in a merge's source: a room's own environment, baked into a cubemap captured from the probe's
 * position, as the merged mesh stands lit by its baked light. Surfaces of the merged mesh inside its `box` reflect it,
 * projected onto the box so that reflections line up with the room's walls, rather than the scene's environment, which
 * lights the surfaces in no probe's box. It stands at the box's centre until moved: capture a room at eye height, away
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
 * How a fragment takes the probes' light: the radiance its probe reflects at it, along its reflection as three bends it
 * toward the normal with roughness, that of the baked light and that of a sky of irradiance 1, which scales by the
 * scene's.
 */
export interface ProbeLighting {
  /** Whether the fragment lies in a probe's box. */
  inside: Node<"bool">;
  lamps: Node<"vec3">;
  sky: Node<"vec3">;
}

/**
 * How far past its box a surface still takes a probe, as a share of the box's smallest side: the walls, floor and
 * ceiling of a room lie on its box, and its windows' frames and glass in the wall's thickness beyond it.
 */
const MARGIN = 0.25;

/**
 * The baked reflection probes of a merged mesh, as its materials light by them: each fragment inside a probe's box
 * reflects the probe's prefiltered cubemaps, along its view projected onto the box, so that reflections line up with
 * its walls. Every probe's faces are one texture array, twelve layers a probe, so that a shader binds one texture and
 * sampler however many probes there are, within the 16 a device without resource tables allows. Positions and
 * directions are in the merged mesh's space, as baked, so that the mesh may move as a whole or be drawn as copies.
 */
export class ProbeSet {
  private readonly faces: TextureNode = texture(new ExternalTexture());
  private gpu: GPUTexture | null = null;

  constructor(private readonly probes: CapturedProbes) {}

  /** How the probes light the fragments of a batch drawn from `origin`, the place its positions are relative to. */
  lighting(origin: number[]): ProbeLighting {
    const { boxes, positions, faces } = this.probes;
    // Where the fragment is in the merged mesh, from its geometry, which a placement of the mesh or of its copies leaves.
    const position = positionGeometry.add(vec3(...origin));
    const merged = (direction: Node<"vec3">) => meshToView.transpose().mul(direction).normalize();
    // The probe of the box nearest the fragment, if within its margin, or -1: a box that holds it is 0 away, and a
    // window between two rooms takes the nearer's.
    const probe = Fn(() => {
      const found = int(-1).toVar();
      const nearest = float(1e30).toVar();
      boxes.forEach((box, i) => {
        const margin = MARGIN * Math.min(box[3] - box[0], box[4] - box[1], box[5] - box[2]);
        const [low, high] = [vec3(box[0], box[1], box[2]), vec3(box[3], box[4], box[5])];
        const away = low.sub(position).max(position.sub(high)).max(0).length();
        If(away.lessThanEqual(margin).and(away.lessThan(nearest)), () => {
          found.assign(i);
          nearest.assign(away);
        });
      });
      return found;
    })();
    const inside = probe.greaterThanEqual(0).select(bool(true), bool(false));
    const reflected = merged(roughness.pow(4).mix(positionViewDirection.negate().reflect(normalView), normalView));
    // Where the reflection leaves its probe's box, seen from where the probe captured.
    const seen = Fn(() => {
      const out = vec3(0).toVar();
      boxes.forEach((box, i) => {
        const [low, high] = [vec3(box[0], box[1], box[2]), vec3(box[3], box[4], box[5])];
        const exits = low.sub(position).div(reflected).max(high.sub(position).div(reflected));
        const exit = position.add(reflected.mul(min(exits.x, exits.y, exits.z).max(0)));
        If(probe.equal(i), () => void out.assign(exit.sub(vec3(...positions[i]))));
      });
      return out;
    })();
    // The prefiltered level three reads for the roughness, of those stored.
    const r = roughness.clamp();
    const level = float(faces.lods).mul(r).mul(float(2).sub(r)).sub(faces.skip).max(0);
    return { inside, lamps: this.sample(probe, 0, seen, level), sky: this.sample(probe, 6, seen, level) };
  }

  /** The six faces from layer `first` of probe `probe`'s, along `direction`, at mip level `level`. */
  private sample(probe: Node<"int">, first: number, direction: Node<"vec3">, level: Node<"float">): Node<"vec3"> {
    return Fn((builder) => {
      this.upload(deviceOf(builder.renderer));
      // three's cubemaps mirror x on WebGPU.
      const d = vec3(direction.x.negate(), direction.yz);
      // The cube face the direction points at and where on it, as WebGPU picks them for a cube texture.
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
      return this.faces.sample(st.mul(0.5).add(0.5)).depth(probe.toFloat().max(0).mul(12).add(first).add(face)).level(level).rgb;
    })();
  }

  /** Upload every probe's faces into one texture array on `device`, once, at the first compile. */
  private upload(device: GPUDevice): void {
    if (this.gpu) return;
    const { size, levels } = this.probes.faces;
    const gpu = (this.gpu = device.createTexture({
      label: "@drawcall/mesh reflection probes",
      format: "rgba16float",
      size: { width: size, height: size, depthOrArrayLayers: 12 * levels.length },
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
    const wrapper = new ExternalTexture(gpu);
    wrapper.isArrayTexture = true;
    this.faces.value = wrapper;
  }

  dispose(): void {
    this.gpu?.destroy();
    this.faces.value.dispose();
  }
}
