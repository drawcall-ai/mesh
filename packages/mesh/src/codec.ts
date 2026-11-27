import type { BakedData, BatchData, TextureImage } from "@drawcall/merge";

// A merged mesh is stored as two entries: its geometry and material table, and its textures as image files, which
// pages block-compress for their GPU. Each is gzip-compressed: the byte length of a JSON header (uint32), the header,
// then files back to back, which the header names by their index. Browsers check the gzip trailer's CRC when they
// inflate, so a corrupt entry fails to decode instead of decoding wrong.

/** A merged mesh's geometry and material table. */
export type Geometry = Omit<BakedData, "images">;

const ARRAYS = ["position", "normal", "tangent", "uv", "color", "materialId", "aoUv", "index"] as const;
type ArrayName = (typeof ARRAYS)[number];

interface GeometryHeader {
  materials: Geometry["materials"];
  /** Each batch, its arrays as files. */
  batches: (Omit<BatchData, ArrayName> & { arrays: Partial<Record<ArrayName, number>> })[];
  aoMap: number | null;
}

interface ImagesHeader {
  /** Each image, its texels as an image file. */
  images: (Omit<TextureImage, "pixels"> & { file: number })[];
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
    aoMap,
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
    const [tangent, uv] = [arrays.tangent, arrays.uv].map((file) => view(Float32Array, file));
    const [materialId, aoUv] = [arrays.materialId, arrays.aoUv].map((file) => view(Uint16Array, file));
    return { material, position, normal, index, tangent, uv, color: view(Uint8Array, arrays.color), materialId, aoUv };
  });
  return { materials: header.materials, batches, aoMap: header.aoMap };
}

/** `images` as image files `encodeImage` writes: lossless for the one-channel AO map, whose values are data. */
export async function encodeImages(
  images: readonly TextureImage[],
  encodeImage: (texels: Uint8Array, width: number, height: number, lossless: boolean) => Promise<Uint8Array>,
): Promise<Uint8Array> {
  const files: Uint8Array[] = [];
  const header: ImagesHeader = { images: [] };
  for (const { pixels, ...image } of images) {
    if (!(pixels instanceof Uint8Array)) throw new Error("@drawcall/mesh: a decoded texture cannot be stored again");
    header.images.push({ ...image, file: files.push(await encodeImage(pixels, image.width, image.height, image.channels === 1)) - 1 });
  }
  return pack(header, files);
}

export async function decodeImages(bytes: Uint8Array, decodeImage: (file: Uint8Array) => Promise<Uint8Array | ImageBitmap>): Promise<TextureImage[]> {
  // The entry's version names this layout, so the header is one `encodeImages` wrote.
  const { header, files } = await unpack<ImagesHeader>(bytes);
  return Promise.all(header.images.map(async ({ file, ...image }) => ({ ...image, pixels: await decodeImage(files[file]) })));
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
