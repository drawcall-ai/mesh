import type { BakedData, BatchData, TextureImage } from "@drawcall/merge";
import { MeshoptDecoder } from "meshoptimizer/decoder";
import { MeshoptEncoder } from "meshoptimizer/encoder";

// A merged mesh is stored as an entry of its geometry and material table, and an entry per texture of its image files,
// which pages block-compress for their GPU as each arrives. Each is the byte length of a JSON header (uint32), the
// header, then files back to back, which the header names by their index. The geometry's arrays are meshoptimizer's
// vertex and index codecs, gzip-compressed, whose trailer browsers check as they inflate; image files are compressed
// already.

/** A merged mesh's geometry and material table. */
export type Geometry = Omit<BakedData, "images">;

/** How an image file is written: lossy colour, data channels lossy at a higher quality, or one grey channel. */
export type ImageKind = "colour" | "data" | "grey";

/**
 * Per vertex array, how meshoptimizer stores it: its bytes per vertex as stored and its filter. Positions and uvs keep
 * an 18- and a 20-bit mantissa, a tenth of a millimetre at 30 m and a tenth of a texel of a 2048² texture repeated 30
 * times; normals and tangents 12 bits of octahedral angle, the w of tangents their handedness.
 */
const ARRAYS = {
  position: { size: 12, filter: "EXPONENTIAL", bits: 18 },
  normal: { size: 8, filter: "OCTAHEDRAL", bits: 12 },
  tangent: { size: 8, filter: "OCTAHEDRAL", bits: 12 },
  uv: { size: 8, filter: "EXPONENTIAL", bits: 20 },
  color: { size: 4, filter: "NONE", bits: 0 },
  // A uint16 per vertex, padded to the codec's 4 bytes.
  materialId: { size: 4, filter: "NONE", bits: 0 },
  aoUv: { size: 4, filter: "NONE", bits: 0 },
} as const;
const VERTEX_ARRAYS = ["position", "normal", "tangent", "uv", "color", "materialId", "aoUv"] as const;
type VertexArray = (typeof VERTEX_ARRAYS)[number];
type ArrayName = VertexArray | "index";

interface GeometryHeader {
  materials: Geometry["materials"];
  /** How many texture entries the mesh has. */
  textures: number;
  /** Each batch, its counts of vertices and indices, and its arrays as files. */
  batches: (Omit<BatchData, ArrayName> & { vertices: number; indices: number; arrays: Partial<Record<ArrayName, number>> })[];
  aoMap: number | null;
}

/** A texture, the texels of each mip level it is given as an image file. */
type ImageHeader = Omit<TextureImage, "pixels"> & { files: number[] };

/** The geometry entry of a merged mesh of `textures` textures. */
export async function encodeGeometry({ materials, batches, aoMap }: Geometry, textures: number): Promise<Uint8Array> {
  await MeshoptEncoder.ready;
  const files: Uint8Array[] = [];
  const header: GeometryHeader = {
    materials,
    textures,
    batches: batches.map((batch) => {
      const vertices = batch.position.length / 3;
      const arrays: GeometryHeader["batches"][number]["arrays"] = {};
      for (const name of VERTEX_ARRAYS) {
        const { size, filter, bits } = ARRAYS[name];
        const array = batch[name];
        if (!array) continue;
        const filtered =
          filter === "EXPONENTIAL" && array instanceof Float32Array
            ? MeshoptEncoder.encodeFilterExp(array, vertices, size, bits)
            : filter === "OCTAHEDRAL" && array instanceof Float32Array
              ? MeshoptEncoder.encodeFilterOct(widened(array, vertices), vertices, size, bits)
              : array instanceof Uint16Array && name === "materialId"
                ? bytes(Uint32Array.from(array))
                : bytes(array);
        arrays[name] = files.push(MeshoptEncoder.encodeVertexBuffer(filtered, vertices, size)) - 1;
      }
      arrays.index = files.push(MeshoptEncoder.encodeIndexBuffer(bytes(batch.index), batch.index.length, 4)) - 1;
      return { material: batch.material, vertices, indices: batch.index.length, arrays };
    }),
    aoMap,
  };
  return gzip(pack(header, files));
}

/** A geometry entry's geometry, and how many texture entries the mesh has. */
export async function decodeGeometry(stored: Uint8Array): Promise<{ geometry: Geometry; textures: number }> {
  await MeshoptDecoder.ready;
  // The entry's version names this layout, so the header is one `encodeGeometry` wrote.
  const { header, files } = unpack<GeometryHeader>(await gunzip(stored));
  const batches = header.batches.map(({ material, vertices, indices, arrays }): BatchData => {
    const decoded = (name: VertexArray) => {
      const file = arrays[name];
      if (file === undefined) return null;
      const { size, filter } = ARRAYS[name];
      const target = new Uint8Array(vertices * size);
      MeshoptDecoder.decodeVertexBuffer(target, vertices, size, files[file], filter);
      return target;
    };
    // Octahedral normals and tangents decode to signed 16-bit units, four per vertex.
    const units = (data: Uint8Array | null, components: 3 | 4) => {
      if (!data) return null;
      const shorts = new Int16Array(data.buffer);
      const out = new Float32Array(vertices * components);
      for (let v = 0; v < vertices; v++) for (let k = 0; k < components; k++) out[components * v + k] = shorts[4 * v + k] / 32767;
      return out;
    };
    const floats = (data: Uint8Array | null) => data && new Float32Array(data.buffer);
    const shorts = (data: Uint8Array | null) => data && new Uint16Array(data.buffer);
    const [position, normal, ids] = [floats(decoded("position")), units(decoded("normal"), 3), decoded("materialId")];
    if (!position || !normal || arrays.index === undefined) throw new Error("@drawcall/mesh: a stored batch has no geometry");
    const index = new Uint32Array(indices);
    MeshoptDecoder.decodeIndexBuffer(new Uint8Array(index.buffer), indices, 4, files[arrays.index]);
    return {
      material,
      position,
      normal,
      tangent: units(decoded("tangent"), 4),
      uv: floats(decoded("uv")),
      color: decoded("color"),
      materialId: ids && Uint16Array.from(new Uint32Array(ids.buffer)),
      aoUv: shorts(decoded("aoUv")),
      index,
    };
  });
  return { geometry: { materials: header.materials, batches, aoMap: header.aoMap }, textures: header.textures };
}

/** The entry of `image`, as image files `encodeImage` writes of its kind: the AO map grey, other linear data as data. */
export async function encodeImage(
  { pixels, ...image }: TextureImage,
  encodeFile: (texels: Uint8Array, width: number, height: number, kind: ImageKind) => Promise<Uint8Array>,
): Promise<Uint8Array> {
  const kind = image.channels === 1 ? "grey" : image.srgb ? "colour" : "data";
  const files = await Promise.all(
    pixels.map((level, mip) => {
      if (!(level instanceof Uint8Array)) throw new Error("@drawcall/mesh: a decoded texture cannot be stored again");
      return encodeFile(level, Math.max(1, image.width >> mip), Math.max(1, image.height >> mip), kind);
    }),
  );
  const header: ImageHeader = { ...image, files: files.map((_, i) => i) };
  return pack(header, files);
}

/** The image of a texture entry, its files decoded. */
export async function decodeImage(stored: Uint8Array, decodeFile: (file: Uint8Array) => Promise<Uint8Array<ArrayBuffer> | ImageBitmap>): Promise<TextureImage> {
  // The entry's version names this layout, so the header is one `encodeImage` wrote.
  const { header, files } = unpack<ImageHeader>(stored);
  const { files: levels, ...image } = header;
  return { ...image, pixels: await Promise.all(levels.map((file) => decodeFile(files[file]))) };
}

function pack(header: object, files: Uint8Array[]): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify({ header, files: files.map((file) => file.byteLength) }));
  const out = new Uint8Array(4 + json.length + files.reduce((sum, file) => sum + file.byteLength, 0));
  new DataView(out.buffer).setUint32(0, json.length, true);
  out.set(json, 4);
  let offset = 4 + json.length;
  for (const file of files) {
    out.set(file, offset);
    offset += file.byteLength;
  }
  return out;
}

function unpack<Header>(raw: Uint8Array): { header: Header; files: Uint8Array[] } {
  const end = 4 + new DataView(raw.buffer, raw.byteOffset, raw.byteLength).getUint32(0, true);
  const { header, files: lengths }: { header: Header; files: number[] } = JSON.parse(new TextDecoder().decode(raw.subarray(4, end)));
  let offset = end;
  const files = lengths.map((length) => {
    const file = raw.subarray(offset, offset + length);
    offset += length;
    return file;
  });
  if (offset !== raw.length) throw new Error("@drawcall/mesh: a stored entry is truncated or has trailing bytes");
  return { header, files };
}

/** `array`'s bytes. */
function bytes(array: ArrayBufferView): Uint8Array {
  return new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
}

/** Three-component `vectors` as four, as the octahedral filter reads them, or tangents as they are. */
function widened(vectors: Float32Array, count: number): Float32Array {
  if (vectors.length === count * 4) return vectors;
  const out = new Float32Array(count * 4);
  for (let v = 0; v < count; v++) out.set(vectors.subarray(3 * v, 3 * v + 3), 4 * v);
  return out;
}

async function gzip(bytes: Uint8Array): Promise<Uint8Array> {
  return transform(bytes, new CompressionStream("gzip"));
}

async function gunzip(bytes: Uint8Array): Promise<Uint8Array> {
  return transform(bytes, new DecompressionStream("gzip"));
}

async function transform(bytes: Uint8Array, stream: CompressionStream | DecompressionStream): Promise<Uint8Array<ArrayBuffer>> {
  // Blob takes views of plain ArrayBuffers only.
  const owned = bytes.buffer instanceof ArrayBuffer ? new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength) : bytes.slice();
  return new Uint8Array(await new Response(new Blob([owned]).stream().pipeThrough(stream)).arrayBuffer());
}
