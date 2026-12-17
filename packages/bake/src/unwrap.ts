import { rebatch, type BatchData } from "@drawcall/merge";
import { XATLAS_WASM } from "./xatlas.ts";

/**
 * The largest baked map, in texels a side, which every WebGPU device samples: a lower density takes over beyond it, with
 * a warning.
 */
const LARGEST = 8192;
/**
 * Texels between the charts of a mipmapped map besides those bilinear filtering reads, which xatlas leaves: the first
 * log2(PADDING) + 1 mip levels keep charts apart. A map without mip levels keeps them a texel apart.
 */
const PADDING = 4;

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
 * A batch unwrapped: with `bakedUv`, and per triangle its chart, or -1 for one at its vertices; a double-sided one's
 * backs also with `bakedBackUv` and their charts.
 */
export interface UnwrappedBatch {
  batch: BatchData;
  charts: Int32Array;
  backCharts: Int32Array | null;
}

/**
 * `batches` unwrapped into one baked map of `density` texels per unit, or less where the map would outgrow LARGEST a
 * side, but for the triangles `atVertices` gives: xatlas cuts their surfaces into charts, each turned level, and packs
 * them into a map as small as they fit, its sides multiples of 4, as block compression needs, splitting vertices on
 * chart seams; the batches `twoSided` gives are unwrapped a second time, for their backs. Each batch with charts comes
 * back with its arrays following its new vertices, their place in the map as `bakedUv`, and as `bakedBackUv` for backs,
 * and the map with the density it holds, 0×0 without charts. A `mipmapped` map is block-compressed, whose charts start
 * on blocks of 4×4 texels.
 */
export async function unwrap(
  batches: BatchData[],
  atVertices: Uint8Array[],
  twoSided: boolean[],
  density: number,
  mipmapped: boolean,
): Promise<{ batches: UnwrappedBatch[]; width: number; height: number; density: number }> {
  const meshes = batches.flatMap(({ index, position, normal }, b) => {
    const charted = index.filter((_, i) => !atVertices[b][Math.floor(i / 3)]);
    const mesh = { batch: b, index: charted, positions: position, normals: normal };
    return !charted.length ? [] : twoSided[b] ? [mesh, { ...mesh, back: true }] : [mesh];
  });
  const unchanged = (batch: BatchData) => ({ batch, charts: new Int32Array(batch.index.length / 3).fill(-1), backCharts: null });
  if (!meshes.length) return { batches: batches.map(unchanged), width: 0, height: 0, density };
  const xatlas = await (module ??= instantiate());
  const sides = (atlas: { width: number; height: number }) => ({ width: Math.ceil(atlas.width / 4) * 4, height: Math.ceil(atlas.height / 4) * 4 });
  const atlas = pack(xatlas, meshes, density, mipmapped, (packed) => {
    const { width, height } = sides(packed);
    return Math.max(width, height) <= LARGEST ? 1 : (0.95 * LARGEST) / Math.max(width, height);
  });
  const { width, height } = sides(atlas);
  const of = (b: number, back: boolean) => atlas.meshes[meshes.findIndex((mesh) => mesh.batch === b && "back" in mesh === back)];
  const unwrapped = batches.map((batch, b) => {
    const front = of(b, false);
    return front ? remap(batch, atVertices[b], front, twoSided[b] ? of(b, true) : undefined, width, height) : unchanged(batch);
  });
  return { batches: unwrapped, width, height, density: atlas.density };
}

type Mesh = { positions: Float32Array; normals: Float32Array; index: Uint32Array };

/**
 * `meshes` cut into charts and packed into one atlas, as far apart as a `mipmapped` map needs, of `density` texels per
 * unit, scaled by what `shrink` gives the size packed until it gives 1: its size in texels and each mesh as xatlas
 * splits it on chart seams, each chart turned level (see `level`).
 */
function pack(
  xatlas: XAtlas,
  meshes: readonly Mesh[],
  density: number,
  mipmapped: boolean,
  shrink: (size: { width: number; height: number }) => number,
): { width: number; height: number; density: number; meshes: Unwrapped[] } {
  const charts = cut(xatlas, meshes, density).map((unwrapped, m) => level(unwrapped, meshes[m].positions));
  return using(xatlas, (atlas, allocate, copy) => {
    const { memory, call } = xatlas;
    for (const { uv, chart, index } of charts) {
      const [u, i, c] = [copy(uv), copy(index), copy(faceCharts(chart, index))];
      const decl = allocate(call("xatlasUvMeshDecl_size"));
      call("xatlasUvMeshDeclInit", decl);
      // xatlas::UvMeshDecl, 4 bytes per field: uvs, indices, faceMaterial, vertexCount, vertexStride, indexCount,
      // indexOffset, indexFormat (1: 32-bit). Each chart its own material keeps charts apart that overlap once turned.
      new Int32Array(memory.buffer, decl, 8).set([u, i, c, uv.length / 2, 8, index.length, 0, 1]);
      const error = call("xatlasAddUvMesh", atlas, decl);
      if (error !== 0) throw new Error(`@drawcall/mesh: xatlas could not pack a merged batch's charts (error ${error})`);
    }
    call("xatlasComputeCharts", atlas, 0);
    // The charts are in texels at `density` already; packed again at a lower density while the map comes out too large,
    // which stops working once the padding between them is most of the map.
    let scale = 1;
    for (let previous = Infinity; ;) {
      packCharts(xatlas, atlas, allocate, { padding: mipmapped ? PADDING : 1, texelsPerUnit: scale, blockAlign: mipmapped });
      const size = { width: call("xatlasAtlas_getWidth", atlas), height: call("xatlasAtlas_getHeight", atlas) };
      const smaller = shrink(size);
      if (smaller === 1) break;
      const side = Math.max(size.width, size.height);
      if (side > 0.98 * previous)
        throw new Error(
          `@drawcall/mesh: the baked map's ${call("xatlasAtlas_getChartCount", atlas)} charts and their padding outgrow its largest size at any density`,
        );
      previous = side;
      scale *= smaller;
    }
    const packed = read(xatlas, atlas, charts.length);
    return {
      width: call("xatlasAtlas_getWidth", atlas),
      height: call("xatlasAtlas_getHeight", atlas),
      density: density * scale,
      // xatlas keeps a UV mesh's vertices and triangles as given, placing them anew.
      meshes: packed.map(({ uv, chart }, m) => ({ ...charts[m], uv, chart })),
    };
  });
}

/** `meshes` cut into charts by xatlas, each mesh split on chart seams, its charts in texels at `density` as xatlas lays them out. */
function cut(xatlas: XAtlas, meshes: readonly Mesh[], density: number): Unwrapped[] {
  return using(xatlas, (atlas, allocate, copy) => {
    const { memory, call } = xatlas;
    for (const { positions, normals, index } of meshes) {
      const [p, n, i] = [copy(positions), copy(normals), copy(index)];
      const decl = allocate(call("xatlasMeshDecl_size"));
      call("xatlasMeshDeclInit", decl);
      // xatlas::MeshDecl, 4 bytes per field: positions, normals, uvs, indices, faceIgnore, faceMaterial,
      // faceVertexCount, vertexCount, three strides in bytes, indexCount, indexOffset, faceCount, indexFormat
      // (1: 32-bit).
      new Int32Array(memory.buffer, decl, 15).set([p, n, 0, i, 0, 0, 0, positions.length / 3, 12, 12, 0, index.length, 0, 0, 1]);
      const error = call("xatlasAddMesh", atlas, decl, meshes.length);
      if (error !== 0) throw new Error(`@drawcall/mesh: xatlas could not unwrap a merged batch (error ${error})`);
    }
    call("xatlasComputeCharts", atlas, 0);
    // Charts are only laid out in texels once packed.
    packCharts(xatlas, atlas, allocate, { padding: 0, texelsPerUnit: density, blockAlign: false });
    return read(xatlas, atlas, meshes.length);
  });
}

/**
 * `unwrapped` with each chart turned, by less than a quarter turn, so that the texel rows run level along its largest
 * triangle, as most edges of architecture run: xatlas lays charts out at any angle, a wall's as askew as its shape makes
 * the fallback it took, and an edge askew to the texels staircases.
 */
function level(unwrapped: Unwrapped, positions: Float32Array): Unwrapped {
  const { from, uv, chart, index } = unwrapped;
  const at = (v: number): Vec3 => [positions[3 * from[v]], positions[3 * from[v] + 1], positions[3 * from[v] + 2]];
  /** Triangle `t`'s corners' vertices and its two edges from the first. */
  const triangle = (t: number) => {
    const [a, b, c] = [index[t], index[t + 1], index[t + 2]];
    return { a, b, c, edges: [minus(at(b), at(a)), minus(at(c), at(a))] as const };
  };
  // Per chart its largest triangle.
  const largest = new Map<number, { t: number; area: number }>();
  for (let t = 0; t < index.length; t += 3) {
    const area = length(cross(...triangle(t).edges));
    const c = chart[index[t]];
    if (area > (largest.get(c)?.area ?? 0)) largest.set(c, { t, area });
  }
  const turns = new Map<number, number>();
  for (const [id, { t }] of largest) {
    const { a, b, c, edges } = triangle(t);
    const n = cross(...edges);
    // Level on the triangle: across the up axis, or along x on a level one.
    const flat: Vec3 = Math.abs(n[1]) < 0.99 * length(n) ? [n[2], 0, -n[0]] : [0, -n[2], n[1]];
    // The level direction as a mix of the triangle's two edges, and the same mix of their texels.
    const [e1, e2] = edges;
    const [g11, g12, g22, h1, h2] = [dot(e1, e1), dot(e1, e2), dot(e2, e2), dot(e1, flat), dot(e2, flat)];
    const det = g11 * g22 - g12 * g12;
    const [s, r] = [(h1 * g22 - h2 * g12) / det, (h2 * g11 - h1 * g12) / det];
    const across = s * (uv[2 * b] - uv[2 * a]) + r * (uv[2 * c] - uv[2 * a]);
    const along = s * (uv[2 * b + 1] - uv[2 * a + 1]) + r * (uv[2 * c + 1] - uv[2 * a + 1]);
    const angle = Math.atan2(along, across);
    turns.set(id, angle - Math.round(angle / (Math.PI / 2)) * (Math.PI / 2));
  }
  const turned = new Float32Array(uv.length);
  for (let v = 0; v < uv.length / 2; v++) {
    const angle = turns.get(chart[v]) ?? 0;
    const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
    turned[2 * v] = cos * uv[2 * v] + sin * uv[2 * v + 1];
    turned[2 * v + 1] = cos * uv[2 * v + 1] - sin * uv[2 * v];
  }
  return { ...unwrapped, uv: turned };
}

type Vec3 = [number, number, number];
const minus = (p: Vec3, q: Vec3): Vec3 => [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
const dot = (p: Vec3, q: Vec3) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
const cross = (p: Vec3, q: Vec3): Vec3 => [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
const length = (p: Vec3) => Math.hypot(...p);

/** Per triangle of `index` its chart, as `chart` gives it per vertex. */
function faceCharts(chart: Uint32Array, index: Uint32Array): Uint32Array {
  return Uint32Array.from({ length: index.length / 3 }, (_, t) => chart[index[3 * t]]);
}

/** `atlas`'s charts packed with xatlas::PackOptions as given, rotateChartsToAxis off, as `level` turns them. */
function packCharts(
  { memory, call }: XAtlas,
  atlas: number,
  allocate: (bytes: number) => number,
  { padding, texelsPerUnit, blockAlign }: { padding: number; texelsPerUnit: number; blockAlign: boolean },
): void {
  const options = allocate(call("xatlasPackOptions_size"));
  call("xatlasPackOptionsInit", options);
  // xatlas::PackOptions: padding in texels, texelsPerUnit, a resolution of 0, for one atlas as large as the charts need,
  // blockAlign, to start charts on the 4x4 blocks block compression divides the map into, and rotateChartsToAxis.
  const view = new DataView(memory.buffer, options);
  view.setInt32(4, padding, true);
  view.setFloat32(8, texelsPerUnit, true);
  view.setInt32(12, 0, true);
  view.setUint8(17, blockAlign ? 1 : 0);
  view.setUint8(20, 0);
  call("xatlasPackCharts", atlas, options);
  if (call("xatlasAtlas_getAtlasCount", atlas) !== 1) throw new Error("@drawcall/mesh: xatlas packed the merged mesh into more than one atlas");
}

/** The `count` output meshes of a packed `atlas`. */
function read({ memory, call }: XAtlas, atlas: number, count: number): Unwrapped[] {
  let charts = 0;
  return Array.from({ length: count }, (_, m): Unwrapped => {
    const mesh = call("xatlasAtlas_getMesh", atlas, m);
    const vertexCount = call("xatlasMesh_getVertexCount", mesh);
    const vertices = call("xatlasMesh_getVertexArray", mesh);
    const from = new Uint32Array(vertexCount),
      uv = new Float32Array(vertexCount * 2),
      chart = new Uint32Array(vertexCount);
    for (let v = 0; v < vertexCount; v++) {
      from[v] = call("xatlasVertex_getXref", vertices, v);
      uv[2 * v] = call("xatlasVertex_getUV0", vertices, v);
      uv[2 * v + 1] = call("xatlasVertex_getUV1", vertices, v);
      chart[v] = charts + call("xatlasVertex_getChartIndex", vertices, v);
    }
    charts += call("xatlasMesh_getChartCount", mesh);
    const index = new Uint32Array(memory.buffer, call("xatlasMesh_getIndexArray", mesh), call("xatlasMesh_getIndexCount", mesh)).slice();
    return { from, uv, chart, index };
  });
}

/** `use` given a new atlas and ways to allocate in xatlas's memory, all freed once it returns. */
function using<T>(
  { memory, call }: XAtlas,
  use: (atlas: number, allocate: (bytes: number) => number, copy: (array: Float32Array | Uint32Array) => number) => T,
): T {
  const atlas = call("xatlasCreate");
  if (!atlas) throw new Error("@drawcall/mesh: xatlas could not create an atlas");
  const freed: number[] = [];
  const allocate = (bytes: number) => {
    const pointer = call("malloc", bytes);
    if (!pointer) throw new Error("@drawcall/mesh: xatlas ran out of memory");
    freed.push(pointer);
    return pointer;
  };
  // Allocations can grow the memory, which detaches earlier views of it.
  const copy = (array: Float32Array | Uint32Array) => {
    const pointer = allocate(array.byteLength);
    new Uint8Array(memory.buffer, pointer, array.byteLength).set(new Uint8Array(array.buffer, array.byteOffset, array.byteLength));
    return pointer;
  };
  try {
    return use(atlas, allocate, copy);
  } finally {
    for (const pointer of freed) call("free", pointer);
    call("xatlasDestroy", atlas);
  }
}

/**
 * `batch` on the vertices of its unwrapped `front`, each vertex taking the arrays of the vertex it came from, split again
 * on the seams of its `back` where it has one, then its triangles `atVertices` gives on their own vertices, at the map's
 * corner. xatlas keeps the order of the triangles it unwraps.
 */
function remap(batch: BatchData, atVertices: Uint8Array, front: Unwrapped, back: Unwrapped | undefined, width: number, height: number): UnwrappedBatch {
  const [from, uvs, backUvs, index, charts, backCharts]: number[][] = [[], [], [], [], [], []];
  const made = new Map<number, number>();
  const vertex = (key: number, source: number, uv: number[], backUv: number[]) => {
    let v = made.get(key);
    if (v === undefined) {
      made.set(key, (v = from.push(source) - 1));
      uvs.push(uv[0] / width, uv[1] / height);
      backUvs.push(backUv[0] / width, backUv[1] / height);
    }
    index.push(v);
  };
  const place = (mesh: Unwrapped | undefined, v: number) => (mesh ? [mesh.uv[2 * v], mesh.uv[2 * v + 1]] : [0, 0]);
  for (let i = 0; i < front.index.length; i++) {
    const [f, b] = [front.index[i], back ? back.index[i] : 0];
    vertex(f * (back?.from.length ?? 1) + b, front.from[f], place(front, f), place(back, b));
    if (i % 3 > 0) continue;
    charts.push(front.chart[f]);
    backCharts.push(back ? back.chart[b] : -1);
  }
  for (let i = 0; i < batch.index.length; i++) {
    if (!atVertices[Math.floor(i / 3)]) continue;
    vertex(-1 - batch.index[i], batch.index[i], [0, 0], [0, 0]);
    if (i % 3 > 0) continue;
    charts.push(-1);
    backCharts.push(-1);
  }
  const normalized = (values: number[]) => Uint16Array.from(values, (v) => Math.round(v * 65535));
  return {
    batch: { ...rebatch(batch, Uint32Array.from(index), from), bakedUv: normalized(uvs), bakedBackUv: back ? normalized(backUvs) : null },
    charts: Int32Array.from(charts),
    backCharts: back ? Int32Array.from(backCharts) : null,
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
