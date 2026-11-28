import { deviceOf } from "@drawcall/bindless";
import {
  Fn,
  If,
  bool,
  float,
  int,
  cameraWorldMatrix,
  min,
  modelWorldMatrixInverse,
  normalView,
  positionLocal,
  positionViewDirection,
  roughness,
  texture,
  vec2,
  vec3,
  vec4,
} from "three/tsl";
import { ExternalTexture, type Node, type TextureNode } from "three/webgpu";
import type { Probes } from "./data.ts";

/** Probes with their cubemaps. */
export type CapturedProbes = Probes & { faces: NonNullable<Probes["faces"]> };

/** How a fragment takes the probes' light. */
export interface ProbeLighting {
  /** Whether the fragment lies in a probe's box. */
  inside: Node<"bool">;
  /** The radiance its probe reflects at it, along its reflection as three bends it toward the normal with roughness. */
  radiance: Node<"vec3">;
  /** The irradiance its probe gives it by its normal, as three's environment gives it. */
  irradiance: Node<"vec3">;
}

/**
 * How far past its box a surface still takes a probe, as a share of the box's smallest side: the walls, floor and
 * ceiling of a room lie on its box.
 */
const MARGIN = 0.02;

/**
 * The baked reflection probes of a merged mesh, as its materials light by them: each fragment inside a probe's box
 * takes the probe's prefiltered cubemap as its environment, reflected along its view projected onto the box, so that
 * reflections line up with its walls, and its irradiance from the roughest level. Every probe's faces are one texture
 * array, six layers a probe, so that a shader binds one texture and sampler however many probes there are, within the
 * 16 a device without resource tables allows. Positions and directions are in the merged mesh's space, as baked, so
 * that the mesh may move as a whole.
 */
export class ProbeSet {
  private readonly faces: TextureNode = texture(new ExternalTexture());
  private gpu: GPUTexture | null = null;

  constructor(private readonly probes: CapturedProbes) {}

  /** How the probes light the fragments of a batch drawn from `origin`, the place its positions are relative to. */
  lighting(origin: number[]): ProbeLighting {
    const { boxes, positions, faces } = this.probes;
    const position = positionLocal.add(vec3(...origin));
    const merged = (direction: Node<"vec3">) => modelWorldMatrixInverse.mul(vec4(direction.transformDirection(cameraWorldMatrix), 0)).xyz.normalize();
    // The probe of the first box that holds the fragment, or -1.
    const probe = Fn(() => {
      const found = int(-1).toVar();
      boxes.forEach((box, i) => {
        const margin = MARGIN * Math.min(box[3] - box[0], box[4] - box[1], box[5] - box[2]);
        const [low, high] = [vec3(box[0] - margin, box[1] - margin, box[2] - margin), vec3(box[3] + margin, box[4] + margin, box[5] + margin)];
        const held = position.greaterThanEqual(low).all().and(position.lessThanEqual(high).all());
        If(found.lessThan(0).and(held), () => void found.assign(i));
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
    return {
      inside,
      radiance: this.sample(probe, seen, level),
      irradiance: this.sample(probe, merged(normalView), float(faces.lods - faces.skip)).mul(Math.PI),
    };
  }

  /** Probe `probe`'s faces along `direction`, at mip level `level`. */
  private sample(probe: Node<"int">, direction: Node<"vec3">, level: Node<"float">): Node<"vec3"> {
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
      return this.faces.sample(st.mul(0.5).add(0.5)).depth(probe.toFloat().max(0).mul(6).add(face)).level(level).rgb;
    })();
  }

  /** Upload every probe's faces into one texture array on `device`, once, at the first compile. */
  private upload(device: GPUDevice): void {
    if (this.gpu) return;
    const { size, levels } = this.probes.faces;
    const gpu = (this.gpu = device.createTexture({
      label: "@drawcall/mesh reflection probes",
      format: "rgba16float",
      size: { width: size, height: size, depthOrArrayLayers: 6 * levels.length },
      mipLevelCount: levels[0].length,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    }));
    levels.forEach((chain, p) =>
      chain.forEach((data, level) => {
        const side = Math.max(1, size >> level);
        device.queue.writeTexture(
          { texture: gpu, mipLevel: level, origin: { x: 0, y: 0, z: 6 * p } },
          data,
          { bytesPerRow: side * 8, rowsPerImage: side },
          { width: side, height: side, depthOrArrayLayers: 6 },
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
