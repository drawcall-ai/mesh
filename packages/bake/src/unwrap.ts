import { rebatch, type BatchData } from "@drawcall/merge";
import { byteOf, sqrtEncoded } from "./encoding.ts";
import { XATLAS_WASM } from "./xatlas.ts";

/**
 * The largest baked map, in texels a side, which every WebGPU device samples: a lower density takes over beyond it, with
 * a warning.
 */
const LARGEST = 8192;
/**
 * Texels between charts besides those bilinear filtering reads, which xatlas leaves: the first log2(PADDING) + 1 mip
 * levels keep charts apart.
 */
const PADDING = 4;
/** The baked map's finest mip levels, which its padding keeps charts apart in. */
export const LEVELS = Math.log2(PADDING) + 1;
/**
 * The side of the white block that triangles taking their AO at their corners point at, and of the map's dimensions a
 * multiple: a whole block of 4×4 texels, as block compression needs, at every level, and on the coarsest a block
 * around its centre.
 */
export const BLOCK = 4 << (LEVELS - 1);

/** Where the white block of a map lies: its first texel's column and row. */
export interface Block {
  x: number;
  y: number;
}

type Call = (...args: number[]) => number;

/** xatlas's WebAssembly module: its memory, and its exported functions by name. */
interface XAtlas {
  memory: WebAssembly.Memory;
  call: (name: string, ...args: number[]) => number;
}

/** xatlas's module, instantiated once, as three's decoders are. */
let module: Promise<XAtlas> | undefined;

/**
 * One output mesh of an atlas: per vertex the input vertex it came from, its place in texels and its chart, unique
 * across the atlas, and its triangles.
 */
interface Unwrapped {
  from: Uint32Array;
  uv: Float32Array;
  chart: Uint32Array;
  index: Uint32Array;
}

/**
 * A batch unwrapped: with `bakedUv` and `baked`, and per triangle its chart, or -1 for the triangles that take their
 * signal at their corners; a double-sided one's backs also with `bakedBackUv` and their charts. With lamps, per vertex
 * the light its corners take, red, green and blue, linear, or NaN for a charted vertex, which takes the map's.
 */
export interface UnwrappedBatch {
  batch: BatchData;
  charts: Int32Array;
  backCharts: Int32Array | null;
  light: Float32Array | null;
}

/** What a triangle takes at each of its corners: the AO of its front and back, then with lamps their light, linear. */
export type Corners = number[][];

/**
 * `batches` unwrapped into one baked map of `density` texels per unit, or less where the map would outgrow LARGEST a
 * side: xatlas cuts their surfaces into charts and packs them into a map as small as they fit, splitting vertices on
 * chart seams; the charted triangles of the batches `twoSided` gives are unwrapped a second time, for their backs. The
 * triangles that `cornered` gives the AO of at their corners take no charts: their corners point at a white block below
 * the charts and carry their AO as `baked`, front and back, vertices of the same values shared; charted ones' carry 1. Each
 * batch comes back with its arrays following its new vertices, their place in the map as `bakedUv`, and as
 * `bakedBackUv` for backs, and their AO, and the map with the density it holds.
 */
export async function unwrap(
  batches: BatchData[],
  cornered: (batch: number, triangle: number) => Corners | null,
  twoSided: (batch: number) => boolean,
  density: number,
  lit: boolean,
): Promise<{ batches: UnwrappedBatch[]; width: number; height: number; density: number; block: Block }> {
  const xatlas = await (module ??= instantiate());
  const triangles = batches.map((batch, b) => {
    const charted: number[] = [];
    const atCorners: [number, Corners][] = [];
    for (let t = 0; t < batch.index.length / 3; t++) {
      const corners = cornered(b, t);
      if (corners) atCorners.push([t, corners]);
      else charted.push(t);
    }
    return { charted, atCorners };
  });
  const meshes = batches.flatMap((batch, b) => {
    const index = Uint32Array.from(triangles[b].charted.flatMap((t) => [batch.index[3 * t], batch.index[3 * t + 1], batch.index[3 * t + 2]]));
    const mesh = { batch: b, index, positions: batch.position, normals: batch.normal };
    return !index.length ? [] : twoSided(b) ? [mesh, { ...mesh, back: true }] : [mesh];
  });
  // A row below for the white block.
  const sides = (atlas: { width: number; height: number }) => ({
    width: Math.max(1, Math.ceil(atlas.width / BLOCK)) * BLOCK,
    height: Math.ceil(atlas.height / BLOCK) * BLOCK + BLOCK,
  });
  // Without triangles to chart, the map is the white block alone.
  const atlas = meshes.length
    ? pack(xatlas, meshes, density, (packed) => {
        const { width, height } = sides(packed);
        return Math.max(width, height) <= LARGEST ? 1 : (0.95 * LARGEST) / Math.max(width, height);
      })
    : { width: 0, height: 0, density, meshes: [] };
  const { width, height } = sides(atlas);
  const block = { x: 0, y: height - BLOCK };
  const of = (b: number, back: boolean) => atlas.meshes[meshes.findIndex((mesh) => mesh.batch === b && "back" in mesh === back)];
  const unwrapped = batches.map((batch, b) => remap(batch, of(b, false), of(b, true), triangles[b].atCorners, width, height, block, lit));
  return { batches: unwrapped, width, height, density: atlas.density, block };
}

/**
 * `meshes` cut into charts and packed into one atlas, `PADDING` texels apart, of `density` texels per unit, scaled by
 * what `shrink` gives the size packed until it gives 1: its size in texels and each mesh as xatlas splits it on chart
 * seams.
 */
function pack(
  { memory, call }: XAtlas,
  meshes: readonly { positions: Float32Array; normals: Float32Array; index: Uint32Array }[],
  density: number,
  shrink: (size: { width: number; height: number }) => number,
): { width: number; height: number; density: number; meshes: Unwrapped[] } {
  const atlas = call("xatlasCreate");
  if (!atlas) throw new Error("@drawcall/mesh: xatlas could not create an atlas");
  const freed: number[] = [];
  const allocate = (bytes: number) => {
    const pointer = call("malloc", bytes);
    if (!pointer) throw new Error("@drawcall/mesh: xatlas ran out of memory");
    freed.push(pointer);
    return pointer;
  };
  const copy = (array: Float32Array | Uint32Array) => {
    const pointer = allocate(array.byteLength);
    new Uint8Array(memory.buffer, pointer, array.byteLength).set(new Uint8Array(array.buffer, array.byteOffset, array.byteLength));
    return pointer;
  };
  try {
    for (const { positions, normals, index } of meshes) {
      const [p, n, i] = [copy(positions), copy(normals), copy(index)];
      const decl = allocate(call("xatlasMeshDecl_size"));
      call("xatlasMeshDeclInit", decl);
      // xatlas::MeshDecl, 4 bytes per field: positions, normals, uvs, indices, faceIgnore, faceMaterial,
      // faceVertexCount, vertexCount, three strides in bytes, indexCount, indexOffset, faceCount, indexFormat
      // (1: 32-bit).
      // Allocations can grow the memory, which detaches earlier views of it.
      new Int32Array(memory.buffer, decl, 15).set([p, n, 0, i, 0, 0, 0, positions.length / 3, 12, 12, 0, index.length, 0, 0, 1]);
      const error = call("xatlasAddMesh", atlas, decl, meshes.length);
      if (error !== 0) throw new Error(`@drawcall/mesh: xatlas could not unwrap a merged batch (error ${error})`);
    }
    call("xatlasComputeCharts", atlas, 0);
    const options = allocate(call("xatlasPackOptions_size"));
    call("xatlasPackOptionsInit", options);
    // xatlas::PackOptions: padding in texels, texelsPerUnit, and a resolution of 0, for one atlas as large as the
    // charts need at that density.
    const view = new DataView(memory.buffer, options);
    view.setInt32(4, PADDING, true);
    view.setInt32(12, 0, true);
    // blockAlign: charts start on 4x4 blocks, as block compression divides the map.
    view.setUint8(17, 1);
    // rotateChartsToAxis off: a chart turned to its hull's axis, such as a wall's under a gable, puts the straight
    // contact shadows along its bands askew to the texels, which staircases them.
    view.setUint8(20, 0);
    // The charts are cut once and packed again at a lower density while the map comes out too large, which stops
    // working once the padding between them is most of the map.
    let texelsPerUnit = density;
    for (let previous = Infinity; ;) {
      // Packing can grow the memory, which detaches earlier views of it.
      new DataView(memory.buffer, options).setFloat32(8, texelsPerUnit, true);
      call("xatlasPackCharts", atlas, options);
      const size = { width: call("xatlasAtlas_getWidth", atlas), height: call("xatlasAtlas_getHeight", atlas) };
      const scale = shrink(size);
      if (scale === 1) break;
      const side = Math.max(size.width, size.height);
      if (side > 0.98 * previous)
        throw new Error(
          `@drawcall/mesh: the baked map's ${call("xatlasAtlas_getChartCount", atlas)} charts and their padding outgrow its largest size at any density`,
        );
      previous = side;
      texelsPerUnit *= scale;
    }
    if (call("xatlasAtlas_getAtlasCount", atlas) !== 1) throw new Error("@drawcall/mesh: xatlas packed the merged mesh into more than one atlas");
    let charts = 0;
    const unwrapped = meshes.map((_, m): Unwrapped => {
      const mesh = call("xatlasAtlas_getMesh", atlas, m);
      const count = call("xatlasMesh_getVertexCount", mesh);
      const vertices = call("xatlasMesh_getVertexArray", mesh);
      const from = new Uint32Array(count),
        uv = new Float32Array(count * 2),
        chart = new Uint32Array(count);
      for (let v = 0; v < count; v++) {
        from[v] = call("xatlasVertex_getXref", vertices, v);
        uv[2 * v] = call("xatlasVertex_getUV0", vertices, v);
        uv[2 * v + 1] = call("xatlasVertex_getUV1", vertices, v);
        chart[v] = charts + call("xatlasVertex_getChartIndex", vertices, v);
      }
      charts += call("xatlasMesh_getChartCount", mesh);
      const index = new Uint32Array(memory.buffer, call("xatlasMesh_getIndexArray", mesh), call("xatlasMesh_getIndexCount", mesh)).slice();
      return { from, uv, chart, index };
    });
    return { width: call("xatlasAtlas_getWidth", atlas), height: call("xatlasAtlas_getHeight", atlas), density: texelsPerUnit, meshes: unwrapped };
  } finally {
    for (const pointer of freed) call("free", pointer);
    call("xatlasDestroy", atlas);
  }
}

/**
 * `batch` on the vertices of its unwrapped `front`, each vertex taking the arrays of the vertex it came from, at AO 1,
 * split again on the seams of its `back` where it has one, then on the vertices of its triangles `atCorners`, one per
 * vertex and AO, which point at the white block. xatlas keeps the order of the triangles it unwraps.
 */
function remap(
  batch: BatchData,
  front: Unwrapped | undefined,
  back: Unwrapped | undefined,
  atCorners: [number, Corners][],
  width: number,
  height: number,
  block: Block,
  lights: boolean,
): UnwrappedBatch {
  const [from, uvs, backUvs, baked, light, index, charts, backCharts]: number[][] = [[], [], [], [], [], [], [], []];
  const made = new Map<string | number, number>();
  const vertex = (key: string | number, source: number, uv: number[], backUv: number[], values: number[] | null) => {
    let v = made.get(key);
    if (v === undefined) {
      made.set(key, (v = from.length));
      from.push(source);
      uvs.push(uv[0] / width, uv[1] / height);
      backUvs.push(backUv[0] / width, backUv[1] / height);
      baked.push(...(values ? [byteOf(values[0], sqrtEncoded), byteOf(values[1], sqrtEncoded)] : [255, 255]), 255, 255);
      light.push(...(values ? values.slice(2, 5) : [NaN, NaN, NaN]));
    }
    index.push(v);
  };
  const place = (mesh: Unwrapped, v: number) => [mesh.uv[2 * v], mesh.uv[2 * v + 1]];
  if (front)
    for (let i = 0; i < front.index.length; i++) {
      const [f, b] = [front.index[i], back ? back.index[i] : 0];
      vertex(-1 - (f * (back?.from.length ?? 1) + b), front.from[f], place(front, f), back ? place(back, b) : [0, 0], null);
      if (i % 3 > 0) continue;
      charts.push(front.chart[f]);
      backCharts.push(back ? back.chart[b] : -1);
    }
  const centre = [block.x + BLOCK / 2, block.y + BLOCK / 2];
  for (const [t, corners] of atCorners) {
    for (let q = 0; q < 3; q++) {
      const source = batch.index[3 * t + q];
      vertex(`${source} ${corners[q]}`, source, centre, centre, corners[q]);
    }
    charts.push(-1);
    backCharts.push(-1);
  }
  const normalized = (values: number[]) => Uint16Array.from(values, (v) => Math.round(v * 65535));
  const remapped = {
    ...rebatch(batch, Uint32Array.from(index), from),
    // A batch of dense meshes alone takes its values at its vertices, with no places in the map.
    bakedUv: front ? normalized(uvs) : null,
    bakedBackUv: back ? normalized(backUvs) : null,
    baked: Uint8Array.from(baked),
  };
  return {
    batch: remapped,
    charts: Int32Array.from(charts),
    backCharts: back ? Int32Array.from(backCharts) : null,
    light: lights && atCorners.length ? Float32Array.from(light) : null,
  };
}

async function instantiate(): Promise<XAtlas> {
  let memory: WebAssembly.Memory | undefined;
  const heap = () => {
    if (!memory) throw new Error("@drawcall/mesh: xatlas is not instantiated");
    return memory;
  };
  // The few imports its Emscripten build needs.
  const imports = {
    env: {
      _abort_js: () => {
        throw new Error("@drawcall/mesh: xatlas aborted");
      },
      _emscripten_runtime_keepalive_clear: () => {},
      _setitimer_js: () => 0,
      emscripten_resize_heap: (requested: number) => {
        heap().grow(Math.ceil(((requested >>> 0) - heap().buffer.byteLength) / 65536));
        return 1;
      },
    },
    wasi_snapshot_preview1: {
      // xatlas prints nothing unless asked; report everything as written.
      fd_write: (_fd: number, iovs: number, count: number, written: number) => {
        const data = new DataView(heap().buffer);
        let bytes = 0;
        for (let i = 0; i < count; i++) bytes += data.getUint32(iovs + i * 8 + 4, true);
        data.setUint32(written, bytes, true);
        return 0;
      },
      proc_exit: (code: number) => {
        throw new Error(`@drawcall/mesh: xatlas exited (${code})`);
      },
    },
  };
  const deflated = Uint8Array.from(atob(XATLAS_WASM), (c) => c.charCodeAt(0));
  const bytes = await new Response(new Blob([deflated]).stream().pipeThrough(new DecompressionStream("deflate-raw"))).arrayBuffer();
  const { exports } = (await WebAssembly.instantiate(bytes, imports)).instance;
  const exported = exports.memory;
  if (!(exported instanceof WebAssembly.Memory)) throw new Error("@drawcall/mesh: xatlas exports no memory");
  memory = exported;
  const functions = new Map<string, Call>();
  const call = (name: string, ...args: number[]) => {
    let f = functions.get(name);
    if (!f) {
      const value = exports[name];
      if (typeof value !== "function") throw new Error(`@drawcall/mesh: xatlas exports no ${name}`);
      f = (...a: number[]) => {
        const result: unknown = Reflect.apply(value, undefined, a);
        // Functions that return nothing give undefined.
        return typeof result === "number" ? result : 0;
      };
      functions.set(name, f);
    }
    return f(...args);
  };
  call("__wasm_call_ctors");
  return { memory: exported, call };
}
