import { deviceOf } from "@drawcall/bindless";
import { AmbientLight, Color, CubeCamera, CubeRenderTarget, HalfFloatType, PMREMGenerator, Scene, type Texture, type WebGPURenderer } from "three/webgpu";
import type { MergedData, Probes } from "../data.ts";
import { MergedMesh } from "../mesh.ts";

/**
 * Capture `merged`'s reflection probes with `renderer`, each as two cubemaps of `resolution` texels a face, which its
 * materials add, the second times the scene's light: the merged mesh lit by its baked light alone, with what glows,
 * and lit by a uniform sky of irradiance 1 through its AO, its openings showing that sky; each prefiltered by
 * roughness as three's PMREMGenerator does, its levels from `resolution` down read back.
 */
export async function capture(merged: MergedData, renderer: WebGPURenderer, resolution: number): Promise<NonNullable<Probes["faces"]>> {
  const { probes, baked } = merged;
  if (!probes) throw new Error("@drawcall/mesh: a merged mesh without reflection probes has nothing to capture");
  const lamps = new MergedMesh({ ...merged, baked: baked && { ...baked, ao: false }, probes: null });
  const sky = new MergedMesh({
    ...merged,
    materials: merged.materials.map((material) => ({ ...material, emissive: [0, 0, 0] })),
    baked: baked && { ...baked, light: false },
    probes: null,
  });
  // three's ambient light gives irradiance, which the materials' AO dims; the sky's radiance is its irradiance over π.
  const scenes = [new Scene().add(lamps), new Scene().add(sky, new AmbientLight("white", 1))];
  scenes[1].background = new Color().setScalar(1 / Math.PI);
  const target = new CubeRenderTarget(resolution, { type: HalfFloatType });
  const generator = new PMREMGenerator(renderer);
  const levels: Uint16Array<ArrayBuffer>[][] = [];
  let shape = { skip: 0, lods: 0 };
  try {
    for (const [i, position] of probes.positions.entries()) {
      const box = probes.boxes[i];
      // Its near and far planes by the box's size, whatever the scene's units.
      const across = Math.hypot(box[3] - box[0], box[4] - box[1], box[5] - box[2]);
      const camera = new CubeCamera(across / 200, across * 200, target);
      camera.position.fromArray(position);
      const captures: Uint16Array<ArrayBuffer>[][] = [];
      for (const scene of scenes) {
        camera.update(renderer, scene);
        const prefiltered = generator.fromCubemap(target.texture);
        try {
          const lods = prefiltered.texture.mipmaps.length - 1;
          // The levels larger than the capture hold nothing it has not.
          const skip = Math.log2(prefiltered.width / resolution);
          shape = { skip, lods };
          captures.push(await readLevels(renderer, prefiltered.texture, skip, lods));
        } finally {
          prefiltered.dispose();
        }
      }
      levels.push(captures[0].map((faces, level) => concatenated(faces, captures[1][level])));
    }
  } finally {
    generator.dispose();
    target.dispose();
    lamps.dispose();
    sky.dispose();
  }
  return { size: resolution, ...shape, levels };
}

/** `a` followed by `b`. */
function concatenated(a: Uint16Array<ArrayBuffer>, b: Uint16Array<ArrayBuffer>): Uint16Array<ArrayBuffer> {
  const out = new Uint16Array(a.length + b.length);
  out.set(a);
  out.set(b, a.length);
  return out;
}

/** Levels `first` to `last` of cube `texture`'s GPU texture, each its six faces as RGBA half floats. */
async function readLevels(renderer: WebGPURenderer, texture: Texture, first: number, last: number): Promise<Uint16Array<ArrayBuffer>[]> {
  const device = deviceOf(renderer);
  const source = gpuTextureOf(renderer, texture);
  const out: Uint16Array<ArrayBuffer>[] = [];
  for (let level = first; level <= last; level++) {
    const side = Math.max(1, source.width >> level);
    // Rows of 256 bytes at least, as copies to buffers need.
    const row = Math.ceil((side * 8) / 256) * 256;
    const buffer = device.createBuffer({ size: row * side * 6, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder({ label: "@drawcall/mesh probe readback" });
    encoder.copyTextureToBuffer(
      { texture: source, mipLevel: level },
      { buffer, bytesPerRow: row, rowsPerImage: side },
      { width: side, height: side, depthOrArrayLayers: 6 },
    );
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const padded = new Uint16Array(buffer.getMappedRange());
    const faces = new Uint16Array(side * side * 4 * 6);
    for (let y = 0; y < side * 6; y++) faces.set(padded.subarray((y * row) / 2, (y * row) / 2 + side * 4), y * side * 4);
    buffer.destroy();
    out.push(faces);
  }
  return out;
}

/** The GPU texture three rendered `texture` into, which its backend's types leave out. */
function gpuTextureOf(renderer: WebGPURenderer, texture: Texture): GPUTexture {
  const data: unknown = Reflect.apply(Reflect.get(renderer.backend, "get"), renderer.backend, [texture]);
  const gpu: unknown = typeof data === "object" && data !== null ? Reflect.get(data, "texture") : undefined;
  if (!isTexture(gpu)) throw new Error("@drawcall/mesh: three rendered a reflection probe into no GPU texture");
  return gpu;
}

const isTexture = (value: unknown): value is GPUTexture => typeof value === "object" && value !== null && "createView" in value && "mipLevelCount" in value;
