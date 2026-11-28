import { deviceOf } from "@drawcall/bindless";
import { normalize, positionWorldDirection, select, vec3 } from "three/tsl";
import { CubeCamera, CubeRenderTarget, HalfFloatType, PMREMGenerator, Scene, type Texture, type WebGPURenderer } from "three/webgpu";
import type { MergedData, Probes } from "../data.ts";
import { MergedMesh } from "../mesh.ts";

/**
 * Capture `merged`'s reflection probes with `renderer`: each a cubemap of `resolution` texels a face, of the merged
 * mesh as its baked light lights it, its openings showing its sky, the source's hemisphere and ambient lights, as
 * radiance, each prefiltered by roughness as three's PMREMGenerator does, its levels from `resolution` down read back.
 */
export async function capture(merged: MergedData, renderer: WebGPURenderer, resolution: number): Promise<NonNullable<Probes["faces"]>> {
  const { probes } = merged;
  if (!probes) throw new Error("@drawcall/mesh: a merged mesh without reflection probes has nothing to capture");
  const mesh = new MergedMesh({ ...merged, probes: null });
  const scene = new Scene().add(mesh);
  const { sky } = probes;
  if (sky) {
    const [above, below] = [sky.above, sky.below].map((irradiance) => vec3(...irradiance.map((v) => v / Math.PI)));
    scene.backgroundNode = select(normalize(positionWorldDirection).y.greaterThanEqual(0), above, below);
  }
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
      camera.update(renderer, scene);
      const prefiltered = generator.fromCubemap(target.texture);
      try {
        const lods = prefiltered.texture.mipmaps.length - 1;
        // The levels larger than the capture hold nothing it has not.
        const skip = Math.log2(prefiltered.width / resolution);
        shape = { skip, lods };
        levels.push(await readLevels(renderer, prefiltered.texture, skip, lods));
      } finally {
        prefiltered.dispose();
      }
    }
  } finally {
    generator.dispose();
    target.dispose();
    mesh.dispose();
  }
  return { size: resolution, ...shape, levels };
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
