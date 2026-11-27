import { bindless, bindlessDevice, deviceOf, type BindlessOptions } from "@drawcall/bindless";
import { Fn, screenCoordinate, uint, uniform, uniformArray, vec2, vec4 } from "three/tsl";
import {
  CompressedTexture,
  Mesh,
  OrthographicCamera,
  PlaneGeometry,
  Scene,
  NearestFilter,
  LinearFilter,
  LinearMipmapLinearFilter,
  LinearMipmapNearestFilter,
  QuadMesh,
  RGBA_S3TC_DXT1_Format,
  RenderTarget,
  RepeatWrapping,
  SRGBColorSpace,
  Vector2,
  WebGPURenderer,
  NodeMaterial,
  type Node,
  type Texture,
} from "three/webgpu";
import { describe, expect, test } from "vitest";

type RGBA = [number, number, number, number];

/** `color` as BC1 stores it, in 5:6:5 bits. */
const packed = ([r, g, b]: RGBA) => (Math.round((r * 31) / 255) << 11) | (Math.round((g * 63) / 255) << 5) | Math.round((b * 31) / 255);
/** `color` as BC1 gives it back. */
const decoded = (color: RGBA): RGBA => {
  const p = packed(color);
  return [Math.round(((p >> 11) * 255) / 31), Math.round((((p >> 5) & 63) * 255) / 63), Math.round(((p & 31) * 255) / 31), 255];
};

/**
 * A BC1 texture of `width`×`height`, whole 4x4 blocks, whose texel x, y of mip level `level` is `texel(x, y, level)`, at
 * most two colours a block: with `mipmapped` every level down to 1², else the first alone.
 */
function bc1(width: number, height: number, texel: (x: number, y: number, level: number) => RGBA, mipmapped = false): CompressedTexture {
  const mipmaps = [];
  for (let level = 0, w = width, h = height; level === 0 || (mipmapped && Math.max(w, h) >= 1); level++, w >>= 1, h >>= 1) {
    const [bw, bh] = [Math.ceil(Math.max(1, w) / 4), Math.ceil(Math.max(1, h) / 4)];
    const data = new Uint8Array(bw * bh * 8);
    for (let by = 0; by < bh; by++)
      for (let bx = 0; bx < bw; bx++) {
        const colors = Array.from({ length: 16 }, (_, i) =>
          packed(texel(Math.min(Math.max(1, w) - 1, bx * 4 + (i % 4)), Math.min(Math.max(1, h) - 1, by * 4 + (i >> 2)), level)),
        );
        const [c0, c1] = [Math.max(...colors), Math.min(...colors)];
        // Colour 0 above colour 1 gives opaque colours; equal ones use colour 0 alone. Index 0 is colour 0, 1 colour 1.
        let indices = 0;
        colors.forEach((color, i) => (indices |= (color === c0 ? 0 : 1) << (2 * i)));
        data.set([c0 & 0xff, c0 >> 8, c1 & 0xff, c1 >> 8, indices & 0xff, (indices >> 8) & 0xff, (indices >> 16) & 0xff, indices >>> 24], (by * bw + bx) * 8);
      }
    mipmaps.push({ data, width: Math.max(1, w), height: Math.max(1, h) });
    if (Math.max(w, h) === 1) break;
  }
  const texture = new CompressedTexture(mipmaps, width, height, RGBA_S3TC_DXT1_Format);
  texture.minFilter = mipmapped ? LinearMipmapLinearFilter : LinearFilter;
  texture.needsUpdate = true;
  return texture;
}

/** A BC1 texture of one colour. */
const solid = (size: number, color: RGBA) => bc1(size, size, () => color);

const devices = new WeakMap<WebGPURenderer, { device: GPUDevice; errors: string[] }>();

/**
 * A renderer whose validation errors `end` checks: on three's own device, as most pages have it, or with `tables` on
 * one with every feature, resource tables included.
 */
async function renderer(tables = false): Promise<WebGPURenderer> {
  const made = new WebGPURenderer(tables ? { device: await bindlessDevice() } : {});
  await made.init();
  const device = deviceOf(made);
  const errors: string[] = [];
  device.addEventListener("uncapturederror", (event) => errors.push(event.error.message));
  devices.set(made, { device, errors });
  return made;
}

/** Free `made`, its textures and its device, having checked that WebGPU reported no errors. */
async function end(made: WebGPURenderer): Promise<void> {
  const used = devices.get(made);
  await used?.device.queue.onSubmittedWorkDone();
  bindless(made).dispose();
  await made.dispose();
  used?.device.destroy();
  expect(used?.errors).toEqual([]);
}

/**
 * A material that colours one pixel per handle, each sampling its handle at `uv`: the handle varies per pixel, as a
 * material table's does per vertex.
 */
function sampling(made: WebGPURenderer, options: BindlessOptions, handles: number[], uv: Vector2 | Node<"vec2">): NodeMaterial {
  const material = new NodeMaterial();
  const list = uniformArray<"uint">(handles, "uint");
  material.fragmentNode = vec4(bindless(made, options).sample(list.element(screenCoordinate.x.toUint()), uv instanceof Vector2 ? uniform(uv) : uv));
  return material;
}

/** The `width` pixels `material` draws. */
async function draw(made: WebGPURenderer, material: NodeMaterial, width: number): Promise<number[][]> {
  const target = new RenderTarget(width, 1);
  made.setRenderTarget(target);
  new QuadMesh(material).render(made);
  made.setRenderTarget(null);
  const pixels = await made.readRenderTargetPixelsAsync(target, 0, 0, width, 1);
  target.dispose();
  return Array.from({ length: width }, (_, i) => Array.from(pixels.slice(4 * i, 4 * i + 4)));
}

/** The pixels of `handles` sampled at `uv` by a new material. */
const drawn = (made: WebGPURenderer, options: BindlessOptions, handles: number[], uv: Vector2) =>
  draw(made, sampling(made, options, handles, uv), handles.length);

const near = (actual: number[][], expected: RGBA[]) => {
  expect(actual).toHaveLength(expected.length);
  actual.forEach((pixel, i) =>
    pixel.forEach((v, c) => expect(Math.abs(v - expected[i][c]), `pixel ${i} channel ${c}: ${pixel} vs ${expected[i]}`).toBeLessThanOrEqual(2)),
  );
};

// Resource tables need Chrome's experimental feature, and on SwiftShader lose the device at the first draw in Chrome
// 159, even without three.
const adapter = await navigator.gpu.requestAdapter();
const swiftShader = adapter?.info.architecture === "swiftshader";
const noTables = swiftShader || !adapter?.features.has("chromium-experimental-sampling-resource-table");

const setups = [
  { name: "texture arrays", tables: false, tableDevice: false },
  // As a page that turns tables off on a device that has them, whose passes all bind its table.
  { name: "texture arrays on a device with resource tables", tables: false, tableDevice: true },
  { name: "resource tables", tables: true, tableDevice: true },
];

for (const { name, tables, tableDevice } of setups) {
  describe.skipIf(tableDevice && noTables)(name, () => {
    const options = { tables };

    test("samples textures of different sizes and shapes by a handle that varies per pixel", async () => {
      const made = await renderer(tableDevice);
      const textures = bindless(made, options);
      expect(textures.tables).toBe(tables);
      const colors: RGBA[] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [0, 255, 255, 255],
      ];
      const sources: Texture[] = [bc1(16, 16, () => colors[0]), bc1(16, 8, () => colors[1]), bc1(8, 4, () => colors[2]), bc1(32, 32, () => colors[3])];
      const handles = sources.map((source) => textures.register(source));
      // Registered textures are copies: the sources may go.
      for (const source of sources) source.dispose();
      near(await drawn(made, options, handles, new Vector2(0.5, 0.5)), colors);
      await end(made);
    });

    test("wraps and filters as each texture's sampler asks", async () => {
      const made = await renderer(tableDevice);
      const textures = bindless(made, options);
      const [red, blue]: RGBA[] = [
        [255, 0, 0, 255],
        [0, 0, 255, 255],
      ];
      const row = (texel: (x: number) => RGBA, set: (texture: CompressedTexture) => void, width = 4) => {
        const texture = bc1(width, 4, texel);
        set(texture);
        return textures.register(texture);
      };
      const nearest = (texture: CompressedTexture) => (texture.magFilter = texture.minFilter = NearestFilter);
      // Red, red, blue, blue: u = 1.25 repeats to the second texel, or clamps to the last.
      const halves = (x: number) => (x < 2 ? red : blue);
      const handles = [row(halves, (t) => (nearest(t), (t.wrapS = RepeatWrapping))), row(halves, nearest)];
      near(await drawn(made, options, handles, new Vector2(1.25, 0.5)), [red, blue]);
      // Without mip levels a texture drawn 32 times smaller reads its texels, not their average: each pixel at the
      // centre of an even, blue texel.
      const stripes = row(
        (x) => (x % 2 ? red : blue),
        (t) => (t.minFilter = t.magFilter = LinearFilter),
        64,
      );
      const centres = vec2(screenCoordinate.x.div(2).add(1 / 128), 0.5);
      near(await draw(made, sampling(made, options, [stripes, stripes], centres), 2), [blue, blue]);
      await end(made);
    });

    test("reads each texture at the mip level its own size gives, when the handle varies per pixel", async () => {
      const made = await renderer(tableDevice);
      const textures = bindless(made, options);
      // Level 0 red, level 1 green, the rest blue: a texel of the 16² texture per pixel reads level 0 of it and level 1
      // of the 32² one.
      const levels = (size: number) => {
        const texture = bc1(size, size, (_x, _y, level): RGBA => [level === 0 ? 255 : 0, level === 1 ? 255 : 0, level > 1 ? 255 : 0, 255], true);
        texture.minFilter = LinearMipmapNearestFilter;
        texture.magFilter = LinearFilter;
        return textures.register(texture);
      };
      const [small, large] = [levels(16), levels(32)];
      const handles = Array.from({ length: 8 }, (_, i) => (i % 2 ? large : small));
      const pixels = await draw(made, sampling(made, options, handles, screenCoordinate.xy.div(16)), handles.length);
      near(
        pixels,
        handles.map((handle): RGBA => (handle === small ? [255, 0, 0, 255] : [0, 255, 0, 255])),
      );
      await end(made);
    });

    test("reads sRGB textures as linear colour", async () => {
      const made = await renderer(tableDevice);
      const textures = bindless(made, options);
      const grey: RGBA = [188, 188, 188, 255];
      const texture = solid(4, grey);
      texture.colorSpace = SRGBColorSpace;
      const linear = (v: number) => Math.round(((v / 255 + 0.055) / 1.055) ** 2.4 * 255);
      const [r, g, b] = decoded(grey);
      near(await drawn(made, options, [textures.register(texture)], new Vector2(0.5, 0.5)), [[linear(r), linear(g), linear(b), 255]]);
      await end(made);
    });

    test("keeps sampling a material's textures after more are registered and some released", async () => {
      const made = await renderer(tableDevice);
      const textures = bindless(made, options);
      const colors: RGBA[] = Array.from({ length: 9 }, (_, i) => decoded([i * 25, 255 - i * 25, 100, 255]));
      const first = colors.slice(0, 2).map((color) => textures.register(solid(8, color)));
      const material = sampling(made, options, first, new Vector2(0.5, 0.5));
      near(await draw(made, material, 2), colors.slice(0, 2));
      const rest = colors.slice(2).map((color) => textures.register(solid(8, color)));
      // The material compiled before the arrays grew samples them as they are now.
      near(await draw(made, material, 2), colors.slice(0, 2));
      near(await drawn(made, options, [...first, ...rest], new Vector2(0.5, 0.5)), colors);
      // Released textures go; the material compiled first, and the arrays it samples, which a new material compacts,
      // keep the rest.
      for (const handle of rest) textures.release(handle);
      expect(() => textures.release(rest[0])).toThrow(/not registered/);
      near(await drawn(made, options, first, new Vector2(0.5, 0.5)), colors.slice(0, 2));
      near(await draw(made, material, 2), colors.slice(0, 2));
      const again = textures.register(solid(8, colors[8]));
      near(await drawn(made, options, [...first, again], new Vector2(0.5, 0.5)), [...colors.slice(0, 2), colors[8]]);
      await end(made);
    });

    test("draws on after letting go of every texture", async () => {
      const made = await renderer(tableDevice);
      const textures = bindless(made, options);
      near(await drawn(made, options, [textures.register(solid(4, [255, 0, 0, 255]))], new Vector2(0.5, 0.5)), [[255, 0, 0, 255]]);
      // A block of BC1, without mip levels.
      expect(textures.byteLength).toBe(8);
      textures.dispose();
      expect(textures.byteLength).toBe(0);
      near(await drawn(made, options, [textures.register(solid(4, [0, 255, 0, 255]))], new Vector2(0.5, 0.5)), [[0, 255, 0, 255]]);
      await end(made);
    });

    test("draws a frame whose later material registers textures as it compiles, after an earlier one drew", async () => {
      const made = await renderer(tableDevice);
      const textures = bindless(made, options);
      const first = textures.register(solid(8, [255, 0, 0, 255]));
      // As a merged mesh's material does: it registers its textures when the frame first compiles it.
      const late = new NodeMaterial();
      late.fragmentNode = Fn(() => vec4(textures.sample(uint(textures.register(solid(8, [0, 0, 255, 255]))), vec2(0.5))))();
      const early = new NodeMaterial();
      early.fragmentNode = vec4(textures.sample(uint(first), vec2(0.5)));
      const half = (material: NodeMaterial, x: number) => new Mesh(new PlaneGeometry(1, 2), material).translateX(x);
      const target = new RenderTarget(2, 1);
      made.setRenderTarget(target);
      made.render(new Scene().add(half(early, -0.5), half(late, 0.5)), new OrthographicCamera(-1, 1, 1, -1, -1, 1));
      made.setRenderTarget(null);
      const pixels = await made.readRenderTargetPixelsAsync(target, 0, 0, 2, 1);
      near(
        [Array.from(pixels.slice(0, 4)), Array.from(pixels.slice(4, 8))],
        [
          [255, 0, 0, 255],
          [0, 0, 255, 255],
        ],
      );
      await end(made);
    });
  });
}

test("texture arrays refuse a texture that needs more arrays than a shader may sample", async () => {
  const made = await renderer();
  const limits = devices.get(made)?.device.limits;
  if (!limits) throw new Error("the renderer has no device");
  // Room for two arrays.
  const textures = bindless(made, { tables: false, reserve: Math.min(limits.maxSampledTexturesPerShaderStage, limits.maxSamplersPerShaderStage) - 2 });
  textures.register(solid(4, [0, 0, 0, 255]));
  textures.register(solid(8, [0, 0, 0, 255]));
  expect(() => textures.register(solid(16, [0, 0, 0, 255]))).toThrow(/beyond the 2 a shader may sample/);
  await end(made);
});

test("a renderer has one set of bindless textures", async () => {
  const made = await renderer();
  expect(() => bindless(made, { reserve: -1 })).toThrow(/whole number/);
  const textures = bindless(made, { tables: false });
  expect(bindless(made)).toBe(textures);
  // Asking for tables on a device without them asks for what it has.
  expect(bindless(made, { tables: true })).toBe(textures);
  expect(() => bindless(made, { reserve: 2 })).toThrow(/were made with/);
  await end(made);
});
