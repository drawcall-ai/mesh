import type { BatchData } from "@drawcall/merge";
import createXAtlas, { type XAtlasModule } from "xatlas-wasm";

/** The largest AO map, in texels a side: a lower density takes over beyond it. */
const LARGEST = 4096;
/** Texels between charts, so that bilinear filtering and the first mip levels never mix two of them. */
const PADDING = 4;
/** The share of an atlas xatlas fills with charts, about. */
const FILL = 0.6;

type Atlas = ReturnType<XAtlasModule["createAtlas"]>;

/** xatlas's WASM module, instantiated once, as three's decoders are. */
let module: Promise<XAtlasModule> | undefined;

/**
 * `batches` unwrapped into one AO map of `density` texels per unit, the triangles that `sparse` picks at a quarter of
 * it, and everything at less where the map would outgrow LARGEST: xatlas cuts their surfaces into charts and packs
 * them, splitting vertices on chart seams. Each batch comes back with its arrays following its new vertices and their
 * place in the map as `aoUv`.
 */
export async function unwrap(
  batches: BatchData[],
  sparse: (batch: number, triangle: number) => boolean,
  density: number,
): Promise<{ batches: BatchData[]; size: number }> {
  const xatlas = await (module ??= createXAtlas());
  // Each batch as two meshes, its dense triangles and its sparse ones, which xatlas sees shrunk to a quarter.
  const groups = batches.flatMap((batch, b) =>
    [false, true].map((isSparse) => {
      const index: number[] = [];
      for (let t = 0; t < batch.index.length / 3; t++) if (sparse(b, t) === isSparse) index.push(...batch.index.subarray(3 * t, 3 * t + 3));
      const scale = isSparse ? 0.25 : 1;
      return { batch: b, index: Uint32Array.from(index), positions: Float32Array.from(batch.position, (v) => v * scale), scale };
    }),
  );
  const meshes = groups.filter(({ index }) => index.length);
  const area = meshes.reduce((sum, { positions, index }) => sum + areaOf(positions, index), 0);
  const size = Math.min(LARGEST, 2 ** Math.ceil(Math.log2(Math.max(4, Math.sqrt(area / FILL) * density))));
  let texelsPerUnit = Math.min(density, Math.sqrt((FILL * size * size) / Math.max(area, 1e-9)));
  for (let attempt = 0; ; attempt++) {
    const atlas = xatlas.createAtlas();
    try {
      for (const { positions, index, batch } of meshes) {
        const error = atlas.addMesh({ positions, normals: batches[batch].normal, indices: index });
        if (error !== 0) throw new Error(`@drawcall/mesh: xatlas could not unwrap a merged batch: ${xatlas.addMeshErrorString(error)}`);
      }
      atlas.generate({}, { padding: PADDING, texelsPerUnit, resolution: size, bilinear: true });
      if (atlas.atlasCount === 1)
        return {
          batches: batches.map((batch, b) =>
            remap(
              batch,
              atlas,
              meshes.flatMap((mesh, i) => (mesh.batch === b ? [i] : [])),
              size,
            ),
          ),
          size,
        };
    } finally {
      atlas.destroy();
    }
    if (attempt === 16) throw new Error(`@drawcall/mesh: xatlas could not pack the merged mesh into one ${size}² AO map`);
    texelsPerUnit *= 0.9;
  }
}

/**
 * `batch` on the vertices of xatlas's meshes `meshes` of it, one after another, each vertex taking the arrays of the
 * vertex it came from, and its place.
 */
function remap(batch: BatchData, atlas: Atlas, meshes: number[], size: number): BatchData {
  const from: number[] = [],
    uvs: number[] = [],
    index: number[] = [];
  for (const m of meshes) {
    const mesh = atlas.getMesh(m);
    const base = from.length;
    for (const { xref, uv } of mesh.vertices) {
      from.push(xref);
      uvs.push(uv[0] / size, uv[1] / size);
    }
    for (const v of mesh.indices) index.push(base + v);
  }
  const pick = <T extends Float32Array | Uint16Array>(array: T | null, itemSize: number, make: (length: number) => T): T | null => {
    if (!array) return null;
    const out = make(from.length * itemSize);
    from.forEach((source, i) => out.set(array.subarray(source * itemSize, source * itemSize + itemSize), i * itemSize));
    return out;
  };
  const floats = (length: number) => new Float32Array(length);
  const shorts = (length: number) => new Uint16Array(length);
  return {
    ...batch,
    position: pick(batch.position, 3, floats) ?? new Float32Array(0),
    normal: pick(batch.normal, 3, floats) ?? new Float32Array(0),
    tangent: pick(batch.tangent, 4, floats),
    uv: pick(batch.uv, 2, floats),
    color: pick(batch.color, 4, shorts),
    materialId: pick(batch.materialId, 1, shorts),
    aoUv: Float32Array.from(uvs),
    index: Uint32Array.from(index),
  };
}

/** The surface area of the triangles `index` names among `p`. */
function areaOf(p: Float32Array, index: Uint32Array): number {
  let area = 0;
  for (let t = 0; t < index.length; t += 3) {
    const [a, b, c] = [index[t], index[t + 1], index[t + 2]];
    const u = [0, 1, 2].map((k) => p[3 * b + k] - p[3 * a + k]),
      v = [0, 1, 2].map((k) => p[3 * c + k] - p[3 * a + k]);
    area += Math.hypot(u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]) / 2;
  }
  return area;
}
