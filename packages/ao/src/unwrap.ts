import { rebatch, type BatchData } from "@drawcall/merge";
import { XATLAS_WASM } from "./xatlas.ts";

/**
 * The largest AO map, in texels a side, which every WebGPU device samples: a lower density takes over beyond it, with
 * a warning.
 */
const LARGEST = 8192;
/**
 * Texels between charts besides those bilinear filtering reads, which xatlas leaves: the first log2(PADDING) + 1 mip
 * levels keep charts apart.
 */
const PADDING = 4;
/** The AO map's mip levels: those its padding keeps apart, so that no texel of the coarsest mixes charts. */
export const LEVELS = Math.log2(PADDING) + 1;
/**
 * What the map's dimensions are a multiple of, and the ramp's height: a whole block of 4×4 texels, as block compression
 * needs, at every level.
 */
const BLOCK = 4 << (LEVELS - 1);
/**
 * The ramp, a row of texels from AO 0 to 1 below the charts, by 1/255 a texel, after `RAMP_END` texels of 0 and before
 * as many of 1: a triangle whose AO is given at its corners points each corner at the texel of its AO, and the GPU
 * interpolates between them, along the ramp, as it would a vertex attribute. A level coarser averages the ramp into
 * a ramp, its ends kept by their texels of 0 and 1.
 */
const RAMP_END = BLOCK / 2;
const RAMP = { width: 256 + 2 * RAMP_END, height: BLOCK };

/** Where the ramp of a map lies: its first texel's column and row. */
export interface Ramp {
  x: number;
  y: number;
}

/** The ramp's texels in a `width` wide map of the ramp at `ramp`, each with its AO. */
export function rampTexels(ramp: Ramp, width: number): { texel: number; ao: number }[] {
  const out: { texel: number; ao: number }[] = [];
  for (let y = ramp.y; y < ramp.y + RAMP.height; y++)
    for (let x = ramp.x; x < ramp.x + RAMP.width; x++) out.push({ texel: y * width + x, ao: Math.min(1, Math.max(0, (x - ramp.x - RAMP_END) / 255)) });
  return out;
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

/** A batch unwrapped: with `aoUv`, and per triangle its chart, or -1 for the triangles on the ramp. */
export interface UnwrappedBatch {
  batch: BatchData;
  charts: Int32Array;
}

/** The AO a triangle takes at each of its corners, on the ramp. */
export type Corners = [number, number, number];

/**
 * `batches` unwrapped into one AO map of `density` texels per unit, or less where the map would outgrow LARGEST a
 * side: xatlas cuts their surfaces into charts and packs them into a map as small as they fit, splitting vertices on
 * chart seams. The triangles that `ramped` gives the AO of at their corners take no charts: their corners point at
 * the ramp, below the charts, vertices of the same AO shared. Each batch comes back with its arrays following its new
 * vertices and their place in the map as `aoUv`, and the map with the density it holds.
 */
export async function unwrap(
  batches: BatchData[],
  ramped: (batch: number, triangle: number) => Corners | null,
  density: number,
): Promise<{ batches: UnwrappedBatch[]; width: number; height: number; density: number; ramp: Ramp }> {
  const xatlas = await (module ??= instantiate());
  const triangles = batches.map((batch, b) => {
    const charted: number[] = [];
    const onRamp: [number, Corners][] = [];
    for (let t = 0; t < batch.index.length / 3; t++) {
      const corners = ramped(b, t);
      if (corners) onRamp.push([t, corners]);
      else charted.push(t);
    }
    return { charted, onRamp };
  });
  const meshes = batches.flatMap((batch, b) => {
    const index = Uint32Array.from(triangles[b].charted.flatMap((t) => [batch.index[3 * t], batch.index[3 * t + 1], batch.index[3 * t + 2]]));
    return index.length ? [{ batch: b, index, positions: batch.position, normals: batch.normal }] : [];
  });
  // A row below for the ramp.
  const sides = (atlas: { width: number; height: number }) => ({
    width: Math.ceil(Math.max(RAMP.width, atlas.width) / BLOCK) * BLOCK,
    height: Math.ceil(atlas.height / BLOCK) * BLOCK + RAMP.height,
  });
  // Without triangles to chart, the map is the ramp alone.
  const atlas = meshes.length
    ? pack(xatlas, meshes, density, (packed) => {
        const { width, height } = sides(packed);
        return Math.max(width, height) <= LARGEST ? 1 : (0.95 * LARGEST) / Math.max(width, height);
      })
    : { width: 0, height: 0, density, meshes: [] };
  const { width, height } = sides(atlas);
  const ramp = { x: 0, y: height - RAMP.height };
  const of = (b: number) => meshes.flatMap((mesh, i) => (mesh.batch === b ? [atlas.meshes[i]] : []));
  const unwrapped = batches.map((batch, b) => remap(batch, of(b), triangles[b].onRamp, width, height, ramp));
  return { batches: unwrapped, width, height, density: atlas.density, ramp };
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
          `@drawcall/mesh: the AO map's ${call("xatlasAtlas_getChartCount", atlas)} charts and their padding outgrow its largest size at any density`,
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
 * `batch` on the vertices of its `meshes`, one after another, each vertex taking the arrays of the vertex it came from,
 * then on the vertices of its triangles `onRamp`, one per vertex and AO, which point at the ramp.
 */
function remap(batch: BatchData, meshes: Unwrapped[], onRamp: [number, Corners][], width: number, height: number, ramp: Ramp): UnwrappedBatch {
  const from: number[] = [],
    uvs: number[] = [],
    index: number[] = [],
    charts: number[] = [];
  for (const mesh of meshes) {
    const base = from.length;
    mesh.from.forEach((source, v) => {
      from.push(source);
      uvs.push(mesh.uv[2 * v] / width, mesh.uv[2 * v + 1] / height);
    });
    for (const v of mesh.index) index.push(base + v);
    for (let t = 0; t < mesh.index.length; t += 3) charts.push(mesh.chart[mesh.index[t]]);
  }
  const made = new Map<number, number>();
  for (const [t, corners] of onRamp)
    for (let q = 0; q < 3; q++) {
      const source = batch.index[3 * t + q];
      const level = Math.round(Math.min(1, Math.max(0, corners[q])) * 255);
      const key = source * 256 + level;
      let v = made.get(key);
      if (v === undefined) {
        made.set(key, (v = from.length));
        from.push(source);
        uvs.push((ramp.x + RAMP_END + level + 0.5) / width, (ramp.y + RAMP.height / 2) / height);
      }
      index.push(v);
    }
  for (let t = 0; t < onRamp.length; t++) charts.push(-1);
  const remapped = { ...rebatch(batch, Uint32Array.from(index), from), aoUv: Uint16Array.from(uvs, (v) => Math.round(v * 65535)) };
  return { batch: remapped, charts: Int32Array.from(charts) };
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
