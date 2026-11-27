import type { BatchData, BlockFormat, MergedData } from "@drawcall/merge";

// A merged mesh is stored as two entries: its geometry and material table, which every block format shares, and its
// textures in one block format. Each is gzip-compressed: the byte length of a JSON header (uint32), the header, then
// files back to back, which the header names by their index. Browsers check the gzip trailer's CRC when they inflate,
// so a corrupt entry fails to decode instead of decoding wrong.

/** A merged mesh's geometry and material table. */
export type Geometry = Pick<MergedData, "materials" | "batches" | "aoMap">;
/** A merged mesh's textures in one block format. */
export type Textures = Pick<MergedData, "format" | "textures">;

const ARRAYS = ["position", "normal", "tangent", "uv", "color", "materialId", "aoUv", "index"] as const;
type ArrayName = (typeof ARRAYS)[number];

interface GeometryHeader {
  materials: Geometry["materials"];
  /** Each batch, its arrays as files. */
  batches: (Omit<BatchData, ArrayName> & { arrays: Partial<Record<ArrayName, number>> })[];
  /** The AO map, its texels as a file. */
  aoMap: { size: number; texels: number } | null;
}

interface TexturesHeader {
  format: BlockFormat;
  /** Each texture, its levels as files. */
  textures: (Omit<Textures["textures"][number], "levels"> & { levels: number[] })[];
}

export async function encodeGeometry({ materials, batches, aoMap }: Geometry): Promise<Uint8Array> {
  const files: Uint8Array[] = [];
  const file = (bytes: Uint8Array) => files.push(bytes) - 1;
  const header: GeometryHeader = {
    materials,
    batches: batches.map((batch) => {
      const arrays: GeometryHeader["batches"][number]["arrays"] = {};
      for (const name of ARRAYS) {
        const array = batch[name];
        if (array) arrays[name] = file(new Uint8Array(array.buffer, array.byteOffset, array.byteLength));
      }
      return { material: batch.material, arrays };
    }),
    aoMap: aoMap && { size: aoMap.size, texels: file(aoMap.texels) },
  };
  return pack(header, files);
}

export async function decodeGeometry(bytes: Uint8Array): Promise<Geometry> {
  // The entry's version names this layout, so the header is one `encodeGeometry` wrote.
  const { header, files } = await unpack<GeometryHeader>(bytes);
  // Geometry gets buffers of its own, which it keeps, so that the entry's buffer goes.
  const view = <T>(Type: { new (buffer: ArrayBuffer): T }, index: number | undefined) => (index === undefined ? null : new Type(files[index].slice().buffer));
  const batches = header.batches.map(({ arrays, material }): BatchData => {
    const [position, normal, index] = [view(Float32Array, arrays.position), view(Float32Array, arrays.normal), view(Uint32Array, arrays.index)];
    if (!position || !normal || !index) throw new Error("@drawcall/mesh: a stored batch has no geometry");
    const [tangent, uv, aoUv] = [arrays.tangent, arrays.uv, arrays.aoUv].map((file) => view(Float32Array, file));
    const [color, materialId] = [arrays.color, arrays.materialId].map((file) => view(Uint16Array, file));
    return { material, position, normal, index, tangent, uv, color, materialId, aoUv };
  });
  const { aoMap } = header;
  return { materials: header.materials, batches, aoMap: aoMap && { size: aoMap.size, texels: files[aoMap.texels].slice() } };
}

export async function encodeTextures({ format, textures }: Textures): Promise<Uint8Array> {
  const files: Uint8Array[] = [];
  const header: TexturesHeader = {
    format,
    textures: textures.map((texture) => ({ ...texture, levels: texture.levels.map((level) => files.push(level) - 1) })),
  };
  return pack(header, files);
}

export async function decodeTextures(bytes: Uint8Array): Promise<Textures> {
  // The entry's version names this layout, so the header is one `encodeTextures` wrote.
  const { header, files } = await unpack<TexturesHeader>(bytes);
  return { format: header.format, textures: header.textures.map((texture) => ({ ...texture, levels: texture.levels.map((level) => files[level]) })) };
}

async function pack(header: object, files: Uint8Array[]): Promise<Uint8Array> {
  const json = new TextEncoder().encode(JSON.stringify({ header, files: files.map((file) => file.byteLength) }));
  const length32 = new Uint8Array(4);
  new DataView(length32.buffer).setUint32(0, json.length, true);
  return transform(new Blob([length32, json, ...files.map(own)]), new CompressionStream("gzip"));
}

async function unpack<Header>(bytes: Uint8Array): Promise<{ header: Header; files: Uint8Array[] }> {
  const raw = await transform(new Blob([own(bytes)]), new DecompressionStream("gzip"));
  const end = 4 + new DataView(raw.buffer).getUint32(0, true);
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

/** `bytes` on a plain ArrayBuffer, as Blob takes it; copied only when it is a view of a shared buffer. */
function own(bytes: Uint8Array): Uint8Array<ArrayBuffer> {
  return bytes.buffer instanceof ArrayBuffer ? new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength) : bytes.slice();
}

async function transform(input: Blob, stream: CompressionStream | DecompressionStream): Promise<Uint8Array<ArrayBuffer>> {
  return new Uint8Array(await new Response(input.stream().pipeThrough(stream)).arrayBuffer());
}
