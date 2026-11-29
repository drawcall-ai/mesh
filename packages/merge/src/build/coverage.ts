import { MirroredRepeatWrapping, RepeatWrapping } from "three/webgpu";
import type { BatchData, MaterialData, TextureImage } from "../data.ts";

/** Samples along a side of a triangle at most, in a lattice of as many squared over it. */
const MOST = 8;

/**
 * Per triangle of an alpha-tested table batch, the share of its surface that alpha testing keeps: its alpha, its base
 * colour map's times its material's opacity and its vertex colours', at or above its material's alpha test, sampled
 * over it about once per texel of the map, which `images` holds as baked. Null for a batch that tests no alpha, whose
 * triangles are whole.
 */
export function coverageOf({ material, uv, color, materialId, index }: BatchData, materials: MaterialData[], images: TextureImage[]): Float32Array | null {
  if (!("state" in material) || !material.state.alphaTested || !materialId) return null;
  const coverage = new Float32Array(index.length / 3);
  for (let t = 0; t < coverage.length; t++) {
    const corners = [index[3 * t], index[3 * t + 1], index[3 * t + 2]];
    const row = materials[materialId[corners[0]]];
    const map = row.maps.map;
    const image = map && images[map.texture];
    const pixels = image?.pixels;
    if (image && !(pixels instanceof Uint8Array)) throw new Error("@drawcall/mesh: a base colour map to test alpha on has no texels");
    const [m0, m1, m2, m3, m4, m5] = map?.transform ?? [1, 0, 0, 0, 1, 0];
    const alpha = (u: number, v: number) => {
      if (!image || !(pixels instanceof Uint8Array)) return 1;
      const x = wrap(m0 * u + m1 * v + m2, image.sampler.wrapS),
        y = wrap(m3 * u + m4 * v + m5, image.sampler.wrapT);
      return (
        pixels[4 * (Math.min(image.height - 1, Math.floor(y * image.height)) * image.width + Math.min(image.width - 1, Math.floor(x * image.width))) + 3] / 255
      );
    };
    const at = (k: number, w: number[]) => (uv ? w[0] * uv[2 * corners[0] + k] + w[1] * uv[2 * corners[1] + k] + w[2] * uv[2 * corners[2] + k] : 0);
    const vertexAlpha = (w: number[]) =>
      color ? (w[0] * color[4 * corners[0] + 3] + w[1] * color[4 * corners[1] + 3] + w[2] * color[4 * corners[2] + 3]) / 255 : 1;
    // As many samples along a side as the triangle spans texels of its map.
    const span = image ? Math.sqrt((Math.abs(uvArea(uv, corners) * (m0 * m4 - m1 * m3)) / 2) * image.width * image.height) : 1;
    const steps = Math.min(MOST, Math.max(1, Math.ceil(span)));
    let kept = 0;
    // The centres of the steps² triangles a lattice of `steps` cuts the triangle into, which sample it evenly.
    for (let i = 0; i < steps; i++)
      for (let j = 0; i + j < steps; j++)
        for (const [a, b] of i + j < steps - 1
          ? [
              [1 / 3, 1 / 3],
              [2 / 3, 2 / 3],
            ]
          : [[1 / 3, 1 / 3]]) {
          const w = [(i + a) / steps, (j + b) / steps];
          const weights = [w[0], w[1], 1 - w[0] - w[1]];
          if (alpha(at(0, weights), at(1, weights)) * row.opacity * vertexAlpha(weights) >= row.alphaTest) kept++;
        }
    coverage[t] = kept / (steps * steps);
  }
  return coverage;
}

/** Twice the signed area of triangle `corners` in uv space. */
function uvArea(uv: Float32Array | null, [a, b, c]: number[]): number {
  if (!uv) return 0;
  return (uv[2 * b] - uv[2 * a]) * (uv[2 * c + 1] - uv[2 * a + 1]) - (uv[2 * c] - uv[2 * a]) * (uv[2 * b + 1] - uv[2 * a + 1]);
}

/** Texture coordinate `s` as a sampler of `mode` wraps it into 0 to 1. */
function wrap(s: number, mode: number): number {
  if (mode === RepeatWrapping) return s - Math.floor(s);
  if (mode === MirroredRepeatWrapping) {
    const period = s - 2 * Math.floor(s / 2);
    return period > 1 ? 2 - period : period;
  }
  return Math.min(1, Math.max(0, s));
}

/**
 * Per material, its mean diffuse colour, linear: its colour times the mean of its base colour map, which `images`
 * holds as baked, and less what is metal, its metalness times the mean of its metalness map, which reflects no diffuse
 * light. Vertex colours multiply it per vertex.
 */
export function albedoOf(materials: MaterialData[], images: TextureImage[]): [number, number, number][] {
  const mean = meanOf(images);
  return materials.map(({ color, metalness, maps }) => {
    const [r, g, b] = maps.map ? mean(maps.map.texture) : [1, 1, 1];
    const diffuse = 1 - metalness * (maps.ormMap ? mean(maps.ormMap.texture)[2] : 1);
    return [color[0] * r * diffuse, color[1] * g * diffuse, color[2] * b * diffuse];
  });
}

/** Per material, its mean emitted radiance, linear: its emission times the mean of its emissive map, which `images` holds as baked. */
export function emissionOf(materials: MaterialData[], images: TextureImage[]): [number, number, number][] {
  const mean = meanOf(images);
  return materials.map(({ emissive, maps }) => {
    const [r, g, b] = maps.emissiveMap ? mean(maps.emissiveMap.texture) : [1, 1, 1];
    return [emissive[0] * r, emissive[1] * g, emissive[2] * b];
  });
}

/** The mean linear values of a map of `images` by its index, colour decoded from sRGB, each map averaged once. */
function meanOf(images: TextureImage[]): (texture: number) => number[] {
  const means = new Map<number, number[]>();
  return (texture) => {
    let mean = means.get(texture);
    if (mean) return mean;
    const { pixels, name, srgb } = images[texture];
    if (!(pixels instanceof Uint8Array)) throw new Error(`@drawcall/mesh: ${name}, a map to bake light off, has no texels`);
    // Every 97th texel, of a map's thousands to millions.
    const sum = [0, 0, 0];
    let count = 0;
    for (let i = 0; i < pixels.length; i += 4 * 97, count++) for (let k = 0; k < 3; k++) sum[k] += (pixels[i + k] / 255) ** (srgb ? 2.2 : 1);
    means.set(texture, (mean = sum.map((v) => v / count)));
    return mean;
  };
}
