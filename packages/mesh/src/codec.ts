import type { BatchData, MergedData } from "./data.js";

// Layout, gzip-compressed: the byte length of a JSON header (uint32), the header, then files that each start at a
// multiple of 8 bytes, so decode views them in place: every batch's arrays and every texture's mip levels, which the
// header names by their file's index. Browsers check the gzip trailer's CRC when they inflate, so a corrupt entry
// fails to decode instead of decoding wrong.

const ARRAYS = ["position", "normal", "tangent", "uv", "color", "materialId", "index"] as const;
type ArrayName = (typeof ARRAYS)[number];

interface Header {
  format: MergedData["format"];
  materials: MergedData["materials"];
  /** Each texture, its levels as files. */
  textures: (Omit<MergedData["textures"][number], "levels"> & { levels: number[] })[];
  /** Each batch, its arrays as files. */
  batches: (Omit<BatchData, ArrayName> & { arrays: Partial<Record<ArrayName, number>> })[];
  /** Every file's byte length. */
  files: number[];
}

export async function encode(merged: MergedData): Promise<Uint8Array> {
  const files: Uint8Array[] = [];
  const file = (bytes: Uint8Array) => files.push(bytes) - 1;
  const batches = merged.batches.map((batch) => {
    const arrays: Header["batches"][number]["arrays"] = {};
    for (const name of ARRAYS) {
      const array = batch[name];
      if (array) arrays[name] = file(new Uint8Array(array.buffer, array.byteOffset, array.byteLength));
    }
    return { material: batch.material, arrays };
  });
  const textures = merged.textures.map((texture) => ({ ...texture, levels: texture.levels.map(file) }));
  const header: Header = { format: merged.format, materials: merged.materials, textures, batches, files: files.map((file) => file.byteLength) };
  const json = new TextEncoder().encode(JSON.stringify(header));
  const length32 = new Uint8Array(4);
  new DataView(length32.buffer).setUint32(0, json.length, true);
  const parts: Uint8Array<ArrayBuffer>[] = [length32, json];
  let length = 4 + json.length;
  for (const file of files) {
    const padding = align(length) - length;
    parts.push(new Uint8Array(padding), own(file));
    length += padding + file.byteLength;
  }
  return transform(new Blob(parts), new CompressionStream("gzip"));
}

export async function decode(bytes: Uint8Array): Promise<MergedData> {
  const raw = await transform(new Blob([own(bytes)]), new DecompressionStream("gzip"));
  const end = 4 + new DataView(raw.buffer).getUint32(0, true);
  // The entry's version names this layout, so the header is one `encode` wrote.
  const header: Header = JSON.parse(new TextDecoder().decode(raw.subarray(4, end)));
  let offset = end;
  const files = header.files.map((length) => {
    offset = align(offset);
    const file = raw.subarray(offset, offset + length);
    offset += length;
    return file;
  });
  if (offset !== raw.length) throw new Error("@drawcall/mesh: a stored scene is truncated or has trailing bytes");
  const view = <T>(Type: { new (buffer: ArrayBuffer, offset: number, length: number): T; BYTES_PER_ELEMENT: number }, index: number | undefined) => {
    if (index === undefined) return null;
    const bytes = files[index];
    return new Type(bytes.buffer, bytes.byteOffset, bytes.byteLength / Type.BYTES_PER_ELEMENT);
  };
  const batches = header.batches.map(({ arrays, material }): BatchData => {
    const [position, normal, index] = [view(Float32Array, arrays.position), view(Float32Array, arrays.normal), view(Uint32Array, arrays.index)];
    if (!position || !normal || !index) throw new Error("@drawcall/mesh: a stored batch has no geometry");
    const [tangent, uv, color] = [arrays.tangent, arrays.uv, arrays.color].map((file) => view(Float32Array, file));
    return { material, position, normal, index, tangent, uv, color, materialId: view(Uint16Array, arrays.materialId) };
  });
  const textures = header.textures.map((texture) => ({ ...texture, levels: texture.levels.map((level) => files[level]) }));
  return { format: header.format, materials: header.materials, textures, batches };
}

/** The next multiple of 8, the largest element size. */
const align = (offset: number): number => Math.ceil(offset / 8) * 8;

/** `bytes` on a plain ArrayBuffer, as Blob takes it; copied only when it is a view of a shared buffer. */
function own(bytes: Uint8Array): Uint8Array<ArrayBuffer> {
  return bytes.buffer instanceof ArrayBuffer ? new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength) : bytes.slice();
}

async function transform(input: Blob, stream: CompressionStream | DecompressionStream): Promise<Uint8Array<ArrayBuffer>> {
  return new Uint8Array(await new Response(input.stream().pipeThrough(stream)).arrayBuffer());
}
