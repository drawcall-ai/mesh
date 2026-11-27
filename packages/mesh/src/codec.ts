import {
  VERTEX_ARRAYS,
  channelsOf,
  rebatch,
  type BakedData,
  type BatchData,
  type DrawnBatch,
  type LightMap,
  type MergedData,
  type TextureImage,
  type VertexArray,
} from "@drawcall/merge";
import { MeshoptDecoder } from "meshoptimizer/decoder";
import { MeshoptEncoder } from "meshoptimizer/encoder";
import { DataUtils } from "three/webgpu";

// A merged mesh is stored as an entry of its geometry and material table, and an entry per texture of its image files,
// which pages block-compress for their GPU as each arrives. Each is the byte length of a JSON header (uint32), the
// header, then files back to back, which the header names by their index. The geometry's arrays are meshoptimizer's
// vertex and index codecs, gzip-compressed, whose trailer browsers check as they inflate; image files, among them an
// inside's baked light, are compressed already.

/** A merged mesh's geometry and material table. */
export type Geometry = Omit<BakedData, "images">;

/** How an image file is written: lossy colour, data channels lossy at a higher quality, one grey channel, or exactly. */
export type ImageKind = "colour" | "data" | "grey" | "exact";

/** Writes RGBA8 `texels`, `width`×`height`, as an image file of `kind`. */
type EncodeFile = (texels: Uint8Array, width: number, height: number, kind: ImageKind) => Promise<Uint8Array>;
/** Decodes an image file to RGBA8 texels, or to a bitmap of them. */
type DecodeFile = (file: Uint8Array) => Promise<Uint8Array<ArrayBuffer> | ImageBitmap>;

/**
 * Per vertex array, how meshoptimizer stores it: its bytes per vertex as stored, per channel for baked values, and its
 * filter. Positions and uvs keep an 18- and a 20-bit mantissa, one exponent shared by a vertex's components: positions
 * from their batch's centre, a quarter of a millimetre 30 m from it however far the batch lies from the origin, and uvs
 * a tenth of a texel of a 2048² texture repeated 30 times; baked values keep 16 bits. Normals and tangents keep 8 bits of
 * octahedral angle, the w of tangents their handedness, and decode to a signed byte per component, as the GPU draws them.
 */
const STORED = {
  position: { bytes: 12, filter: "EXPONENTIAL", bits: 18 },
  normal: { bytes: 4, filter: "OCTAHEDRAL", bits: 8 },
  tangent: { bytes: 4, filter: "OCTAHEDRAL", bits: 8 },
  uv: { bytes: 8, filter: "EXPONENTIAL", bits: 20 },
  color: { bytes: 4, filter: "NONE", bits: 0 },
  // A uint16 per vertex, padded to the codec's 4 bytes.
  materialId: { bytes: 4, filter: "NONE", bits: 0 },
  bakedUv: { bytes: 4, filter: "NONE", bits: 0 },
  bakedBackUv: { bytes: 4, filter: "NONE", bits: 0 },
  baked: { bytes: 4, filter: "EXPONENTIAL", bits: 16 },
  bakedBack: { bytes: 4, filter: "EXPONENTIAL", bits: 16 },
} as const satisfies Record<VertexArray, { bytes: number; filter: string; bits: number }>;
type ArrayName = VertexArray | "index";

interface GeometryHeader {
  materials: Geometry["materials"];
  /** Each batch, its counts of vertices and indices, the centre of its bounds, and its arrays as files. */
  batches: (Omit<BatchData, ArrayName | "origin"> & { vertices: number; indices: number; centre: number[]; arrays: Partial<Record<ArrayName, number>> })[];
  /** What was baked, an inside's light map as its size and files. */
  baked: { kind: "ao"; map: number | null } | { kind: "light"; map: { width: number; height: number; files: number[] } | null } | null;
}

/** A texture, the texels of each mip level it is given as an image file. */
type ImageHeader = Omit<TextureImage, "pixels"> & { files: number[] };

/**
 * Each texture: one of a single colour, which a page makes itself, with that colour, or null for one stored in a
 * texture entry of its index.
 */
type TexturesHeader = ((Omit<TextureImage, "pixels"> & { fill: number[] }) | null)[];

/** The textures entry of a merged mesh of `images`: which have entries of their own, and those of a single colour. */
export function encodeTextures(images: readonly TextureImage[]): Uint8Array {
  const header: TexturesHeader = images.map(({ pixels, ...image }) => {
    const fill = fillOf(pixels);
    return fill ? { ...image, fill } : null;
  });
  return new TextEncoder().encode(JSON.stringify(header));
}

/** A textures entry's textures: the image of one of a single colour, or null for one in its entry. */
export function decodeTextures(stored: Uint8Array): (TextureImage | null)[] {
  // The entry's version names this layout, so the header is one `encodeTextures` wrote.
  const header: TexturesHeader = JSON.parse(new TextDecoder().decode(stored));
  return header.map((texture) => {
    if (!texture) return null;
    const { fill, ...image } = texture;
    const pixels = new Uint8Array(image.width * image.height * 4);
    for (let i = 0; i < pixels.length; i++) pixels[i] = fill[i % 4];
    return { ...image, pixels: [pixels] };
  });
}

/** The geometry entry of a merged mesh. */
export async function encodeGeometry({ materials, batches, baked }: Geometry, encodeFile: EncodeFile): Promise<Uint8Array> {
  await MeshoptEncoder.ready;
  const files: Uint8Array[] = [];
  const light = baked?.kind === "light" && baked.map ? await encodeLight(baked.map, encodeFile) : [];
  const header: GeometryHeader = {
    materials,
    batches: batches.map((unordered) => {
      const batch = reordered(unordered);
      const vertices = batch.position.length / 3;
      const centre = [0, 1, 2].map((k) => {
        let [low, high] = [Infinity, -Infinity];
        for (let v = 0; v < vertices; v++) [low, high] = [Math.min(low, batch.position[3 * v + k]), Math.max(high, batch.position[3 * v + k])];
        return (low + high) / 2;
      });
      batch.position = batch.position.map((x, i) => x - centre[i % 3]);
      const arrays: GeometryHeader["batches"][number]["arrays"] = {};
      for (const name of VERTEX_ARRAYS) {
        const array = batch[name];
        if (!array) continue;
        const { filter, bits } = STORED[name];
        const size = sizeOf(name, baked);
        const filtered =
          filter === "EXPONENTIAL" && array instanceof Float32Array
            ? MeshoptEncoder.encodeFilterExp(array, vertices, size, bits)
            : filter === "OCTAHEDRAL" && array instanceof Float32Array
              ? MeshoptEncoder.encodeFilterOct(widened(array, vertices), vertices, size, bits)
              : name === "materialId"
                ? bytes(Uint32Array.from(array))
                : bytes(array);
        arrays[name] = files.push(MeshoptEncoder.encodeVertexBuffer(filtered, vertices, size)) - 1;
      }
      arrays.index = files.push(MeshoptEncoder.encodeIndexBuffer(bytes(batch.index), batch.index.length, 4)) - 1;
      return { material: batch.material, vertices, indices: batch.index.length, centre, arrays };
    }),
    baked:
      baked?.kind === "light"
        ? { kind: "light", map: baked.map && { width: baked.map.width, height: baked.map.height, files: light.map((file) => files.push(file) - 1) } }
        : baked,
  };
  return gzip(pack(header, files));
}

/** A geometry entry's geometry. */
export async function decodeGeometry(stored: Uint8Array, decodeFile: DecodeFile): Promise<Omit<MergedData, "format" | "textures">> {
  await MeshoptDecoder.ready;
  // The entry's version names this layout, so the header is one `encodeGeometry` wrote.
  const { header, files } = unpack<GeometryHeader>(await gunzip(stored));
  const batches = header.batches.map(({ material, vertices, indices, centre, arrays }): DrawnBatch => {
    const decoded = (name: VertexArray) => {
      const file = arrays[name];
      if (file === undefined) return null;
      const { filter } = STORED[name];
      const size = sizeOf(name, header.baked);
      const target = new Uint8Array(vertices * size);
      MeshoptDecoder.decodeVertexBuffer(target, vertices, size, files[file], filter);
      return target;
    };
    // Octahedral normals and tangents decode to a signed byte per component, four per vertex.
    const units = (data: Uint8Array | null) => data && new Int8Array(data.buffer);
    const floats = (data: Uint8Array | null) => data && new Float32Array(data.buffer);
    const shorts = (data: Uint8Array | null) => data && new Uint16Array(data.buffer);
    const [position, normal, ids] = [floats(decoded("position")), units(decoded("normal")), decoded("materialId")];
    if (!position || !normal || arrays.index === undefined) throw new Error("@drawcall/mesh: a stored batch has no geometry");
    const index = new Uint32Array(indices);
    MeshoptDecoder.decodeIndexBuffer(new Uint8Array(index.buffer), indices, 4, files[arrays.index]);
    return {
      material,
      position,
      normal,
      tangent: units(decoded("tangent")),
      uv: floats(decoded("uv")),
      color: decoded("color"),
      materialId: ids && Uint16Array.from(new Uint32Array(ids.buffer)),
      bakedUv: shorts(decoded("bakedUv")),
      bakedBackUv: shorts(decoded("bakedBackUv")),
      baked: floats(decoded("baked")),
      bakedBack: floats(decoded("bakedBack")),
      index,
      origin: centre,
    };
  });
  const { baked } = header;
  if (baked?.kind !== "light") return { materials: header.materials, batches, baked };
  const map = baked.map && {
    width: baked.map.width,
    height: baked.map.height,
    texels: await decodeLight(
      baked.map.files.map((file) => files[file]),
      decodeFile,
    ),
  };
  return { materials: header.materials, batches, baked: { kind: "light", map } };
}

/** The bytes per vertex array `name` stores of a vertex, baked values by what was `baked`. */
function sizeOf(name: VertexArray, baked: { kind: "ao" | "light" } | null): number {
  const { bytes } = STORED[name];
  return name === "baked" || name === "bakedBack" ? bytes * channelsOf(baked?.kind ?? "ao") : bytes;
}

/**
 * An inside's baked light as two lossless image files of shared exponents, as Radiance's RGBE: the lamplight's red,
 * green and blue mantissas, then its exponent and the sky light's mantissa and exponent, a byte each, every texel
 * opaque, as browsers decode it exactly. A value is its mantissa / 255 times 2 to its exponent less 128.
 */
async function encodeLight({ width, height, texels }: LightMap, encodeFile: EncodeFile): Promise<Uint8Array[]> {
  const [lamp, rest] = [new Uint8Array(width * height * 4).fill(255), new Uint8Array(width * height * 4).fill(255)];
  const shared = (values: number[]): [number, number[]] => {
    const max = Math.max(...values);
    if (!(max >= 2 ** -100)) return [0, values.map(() => 0)];
    const exponent = Math.floor(Math.log2(max)) + 1;
    return [exponent + 128, values.map((value) => Math.min(255, Math.round((value / 2 ** exponent) * 255)))];
  };
  for (let t = 0; t < width * height; t++) {
    const [sky, red, green, blue] = Array.from(texels.subarray(4 * t, 4 * t + 4), DataUtils.fromHalfFloat);
    const [lampExponent, mantissas] = shared([red, green, blue]);
    const [skyExponent, [skyMantissa]] = shared([sky]);
    lamp.set(mantissas, 4 * t);
    rest.set([lampExponent, skyMantissa, skyExponent], 4 * t);
  }
  return Promise.all([lamp, rest].map((image) => encodeFile(image, width, height, "exact")));
}

async function decodeLight(files: Uint8Array[], decodeFile: DecodeFile): Promise<Uint16Array<ArrayBuffer>> {
  const [lamp, rest] = await Promise.all(files.map(async (file) => pixelsOf(await decodeFile(file))));
  // Each half float by its exponent and mantissa.
  const halves = Uint16Array.from({ length: 1 << 16 }, (_, i) => DataUtils.toHalfFloat(Math.min(65504, ((i & 255) / 255) * 2 ** ((i >> 8) - 128))));
  const texels = new Uint16Array(lamp.length);
  for (let i = 0; i < lamp.length; i += 4) {
    texels[i] = halves[(rest[i + 2] << 8) | rest[i + 1]];
    for (let k = 0; k < 3; k++) texels[i + 1 + k] = halves[(rest[i] << 8) | lamp[i + k]];
  }
  return texels;
}

/** The RGBA8 texels of a decoded image file, read from a bitmap through a canvas, exact for an opaque one. */
function pixelsOf(image: Uint8Array | ImageBitmap): Uint8Array {
  if (image instanceof Uint8Array) return image;
  const context = new OffscreenCanvas(image.width, image.height).getContext("2d");
  if (!context) throw new Error("@drawcall/mesh: this browser cannot read an image's texels");
  context.drawImage(image, 0, 0);
  return new Uint8Array(context.getImageData(0, 0, image.width, image.height).data.buffer);
}

/** The colour of every texel of an image given its first level alone, if they all have one. */
export function fillOf(pixels: TextureImage["pixels"]): number[] | null {
  const [first] = pixels;
  if (pixels.length > 1 || !(first instanceof Uint8Array)) return null;
  for (let i = 4; i < first.length; i++) if (first[i] !== first[i % 4]) return null;
  return Array.from(first.subarray(0, 4));
}

/** The entry of `image`, as image files of its kind: the baked AO map grey, other colour as colour, linear data as data. */
export async function encodeImage({ pixels, ...image }: TextureImage, encodeFile: EncodeFile): Promise<Uint8Array> {
  const [first] = pixels;
  if (!(first instanceof Uint8Array)) throw new Error("@drawcall/mesh: a decoded texture cannot be stored again");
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
export async function decodeImage(stored: Uint8Array, decodeFile: DecodeFile): Promise<TextureImage> {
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

/**
 * `batch` with its triangles in the order a GPU's vertex cache reuses most and its vertices in the order they are
 * first drawn, those it draws only: meshoptimizer's codecs store such a batch in fewer bytes.
 */
function reordered(batch: BatchData): BatchData {
  const index = batch.index.slice();
  const [remap, vertices] = MeshoptEncoder.reorderMesh(index, true, true);
  // The source of each new vertex; vertices no triangle draws map past them.
  const from = new Uint32Array(vertices);
  remap.forEach((to, source) => {
    if (to < vertices) from[to] = source;
  });
  return rebatch(batch, index, from);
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
