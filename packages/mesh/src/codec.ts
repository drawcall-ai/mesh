import type { BatchData, MergedData } from "./merged.js";

// Layout, gzip-compressed: the byte length of a JSON header (uint32), the header, then files that each start at a
// multiple of 8 bytes, so decode views them in place: every batch's arrays, then every texture's mip levels. Browsers
// check the gzip trailer's CRC when they inflate, so a corrupt entry fails to decode instead of decoding wrong.

const ARRAYS = ["position", "normal", "tangent", "uv", "color", "materialId", "index"] as const;
type ArrayName = (typeof ARRAYS)[number];
/** The arrays a batch may lack. */
type Optional = "tangent" | "uv" | "color" | "materialId";

interface Header {
  format: MergedData["format"];
  materials: MergedData["materials"];
  /** Each texture without its levels, which are its `size` log 2 + 1 files. */
  textures: Omit<MergedData["textures"][number], "levels">[];
  /** Each batch without its arrays, and which of the optional ones it has. */
  batches: (Omit<BatchData, ArrayName> & { arrays: Optional[] })[];
  /** Every file's byte length. */
  files: number[];
}

export async function encode(merged: MergedData): Promise<Uint8Array> {
  const files: Uint8Array[] = [];
  const batches = merged.batches.map((batch) => {
    const arrays: Optional[] = [];
    for (const name of ARRAYS) {
      const array = batch[name];
      if (!array) continue;
      files.push(new Uint8Array(array.buffer, array.byteOffset, array.byteLength));
      if (name !== "position" && name !== "normal" && name !== "index") arrays.push(name);
    }
    return { material: batch.material, arrays };
  });
  const textures = merged.textures.map(({ levels, ...texture }) => {
    files.push(...levels);
    return texture;
  });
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
  const header: Header = JSON.parse(new TextDecoder().decode(raw.subarray(4, end)));
  let offset = end;
  const files = header.files.map((length) => {
    offset = align(offset);
    const file = raw.subarray(offset, offset + length);
    offset += length;
    return file;
  });
  if (offset !== raw.length) throw new Error("@drawcall/mesh: a stored scene is truncated or has trailing bytes");
  let next = 0;
  const take = () => files[next++];
  const view = <T>(Type: { new (buffer: ArrayBuffer, offset: number, length: number): T; BYTES_PER_ELEMENT: number }, file: Uint8Array<ArrayBuffer>) =>
    new Type(file.buffer, file.byteOffset, file.byteLength / Type.BYTES_PER_ELEMENT);
  const batches = header.batches.map(({ arrays, ...batch }): BatchData => {
    const has = new Set(arrays);
    const float = (name: Optional) => (has.has(name) ? view(Float32Array, take()) : null);
    const position = view(Float32Array, take()),
      normal = view(Float32Array, take()),
      tangent = float("tangent"),
      uv = float("uv"),
      color = float("color"),
      materialId = has.has("materialId") ? view(Uint16Array, take()) : null,
      index = view(Uint32Array, take());
    return { ...batch, position, normal, tangent, uv, color, materialId, index };
  });
  const textures = header.textures.map((texture) => ({ ...texture, levels: Array.from({ length: Math.log2(texture.size) + 1 }, take) }));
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
