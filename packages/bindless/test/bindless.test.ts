import { bindless, bindlessDevice, deviceOf, type BindlessOptions } from "@drawcall/bindless";
import { Fn, screenCoordinate, uint, uniform, uniformArray, vec2, vec4 } from "three/tsl";
import {
  CompressedTexture,
  DataTexture,
  Mesh,
  OrthographicCamera,
  PlaneGeometry,
  Scene,
  NearestFilter,
  LinearFilter,
  LinearMipmapLinearFilter,
  LinearMipmapNearestFilter,
  NoColorSpace,
  QuadMesh,
  RGBAFormat,
  RGBA_S3TC_DXT1_Format,
  RenderTarget,
  RepeatWrapping,
  SRGBColorSpace,
  UnsignedByteType,
  Vector2,
  WebGPURenderer,
  NodeMaterial,
  type Node,
  type Texture,
} from "three/webgpu";
import { describe, expect, test } from "vitest";

type RGBA = [number, number, number, number];

/** A `width`×`height` texture of one colour, or of `texels` in row order. */
function image(width: number, height: number, color: RGBA, texels?: RGBA[]): DataTexture {
  const data = new Uint8Array(width * height * 4);
  for (let i = 0; i < width * height; i++) data.set(texels?.[i] ?? color, 4 * i);
  const texture = new DataTexture(data, width, height, RGBAFormat, UnsignedByteType);
  texture.colorSpace = NoColorSpace;
  texture.needsUpdate = true;
  return texture;
}

/** A BC1 texture `size`² with every mip level, each of one opaque colour of 5:6:5 bits: `colors[level]`, or the last. */
function bc1(size: number, ...colors: number[]): CompressedTexture {
  const mipmaps = [];
  for (let side = size, level = 0; side >= 1; side >>= 1, level++) {
    const blocks = Math.ceil(side / 4) ** 2;
    const data = new Uint8Array(blocks * 8);
    const color565 = colors[Math.min(level, colors.length - 1)];
    // colour 0 above colour 1 (black), every index 0: each texel is colour 0
    for (let b = 0; b < blocks; b++) data.set([color565 & 0xff, color565 >> 8, 0, 0, 0, 0, 0, 0], b * 8);
    mipmaps.push({ data, width: side, height: side });
  }
  const texture = new CompressedTexture(mipmaps, size, size, RGBA_S3TC_DXT1_Format);
  texture.needsUpdate = true;
  return texture;
}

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

    test("samples textures of different sizes, shapes and formats by a handle that varies per pixel", async () => {
      const made = await renderer(tableDevice);
      const textures = bindless(made, options);
      expect(textures.tables).toBe(tables);
      const sources: Texture[] = [
        image(16, 16, [255, 0, 0, 255]),
        image(16, 8, [0, 255, 0, 255]),
        image(10, 6, [0, 0, 255, 255]),
        image(32, 32, [255, 255, 0, 255]),
        bc1(16, 0x07ff),
      ];
      const handles = sources.map((source) => textures.register(source));
      // Registered textures are copies: the sources may go.
      for (const source of sources) source.dispose();
      near(await drawn(made, options, handles, new Vector2(0.5, 0.5)), [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
        [0, 255, 255, 255],
      ]);
      await end(made);
    });

    test("wraps and filters as each texture's sampler asks", async () => {
      const made = await renderer(tableDevice);
      const textures = bindless(made, options);
      const row = (texels: RGBA[], set: (texture: DataTexture) => void) => {
        const texture = image(texels.length, 1, [0, 0, 0, 255], texels);
        set(texture);
        return textures.register(texture);
      };
      const [red, green, blue]: RGBA[] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
      ];
      const nearest = (texture: DataTexture) => (texture.magFilter = texture.minFilter = NearestFilter);
      // u = 1.25 repeats to the first texel, or clamps to the last.
      const handles = [row([red, blue], (t) => (nearest(t), (t.wrapS = RepeatWrapping))), row([red, blue], nearest)];
      near(await drawn(made, options, handles, new Vector2(1.25, 0.5)), [red, blue]);
      // Three texels stretched to four stay sharp under nearest filtering.
      near(await drawn(made, options, [row([red, green, blue], nearest)], new Vector2(0.4, 0.5)), [green]);
      // Without mipmaps a texture drawn 32 times smaller reads its texels, not their average.
      const stripes = row(
        Array.from({ length: 64 }, (_, i): RGBA => (i % 2 ? red : blue)),
        (t) => (t.minFilter = t.magFilter = LinearFilter),
      );
      // Each pixel at the centre of an even, blue texel.
      const centres = vec2(screenCoordinate.x.div(2).add(1 / 128), 0.5);
      near(await draw(made, sampling(made, options, [stripes, stripes], centres), 2), [blue, blue]);
      // With them, it reads their average, which texture arrays filter down from the first level themselves.
      const averaged = row(
        Array.from({ length: 64 }, (_, i): RGBA => (i % 2 ? red : blue)),
        (t) => ((t.minFilter = LinearMipmapLinearFilter), (t.magFilter = LinearFilter), (t.generateMipmaps = true)),
      );
      near(await draw(made, sampling(made, options, [averaged, averaged], centres), 2), [
        [128, 0, 128, 255],
        [128, 0, 128, 255],
      ]);
      await end(made);
    });

    test("reads each texture at the mip level its own size gives, when the handle varies per pixel", async () => {
      const made = await renderer(tableDevice);
      const textures = bindless(made, options);
      // Level 0 red, level 1 green, the rest blue: a texel of the 16² texture per pixel reads level 0 of it and level 1
      // of the 32² one.
      const levels = (size: number) => {
        const texture = bc1(size, 0xf800, 0x07e0, 0x001f);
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
      const texture = image(4, 4, [188, 188, 188, 255]);
      texture.colorSpace = SRGBColorSpace;
      // sRGB 188 is linear 0.5
      near(await drawn(made, options, [textures.register(texture)], new Vector2(0.5, 0.5)), [[128, 128, 128, 255]]);
      await end(made);
    });

    test("keeps sampling a material's textures after more are registered and some released", async () => {
      const made = await renderer(tableDevice);
      const textures = bindless(made, options);
      const colors: RGBA[] = Array.from({ length: 9 }, (_, i) => [i * 25, 255 - i * 25, 100, 255]);
      const first = colors.slice(0, 2).map((color) => textures.register(image(8, 8, color)));
      const material = sampling(made, options, first, new Vector2(0.5, 0.5));
      near(await draw(made, material, 2), colors.slice(0, 2));
      const rest = colors.slice(2).map((color) => textures.register(image(8, 8, color)));
      // The material compiled before the arrays grew samples them as they are now.
      near(await draw(made, material, 2), colors.slice(0, 2));
      near(await drawn(made, options, [...first, ...rest], new Vector2(0.5, 0.5)), colors);
      // Released textures go; the material compiled first, and the arrays it samples, which a new material compacts,
      // keep the rest.
      for (const handle of rest) textures.release(handle);
      expect(() => textures.release(rest[0])).toThrow(/not registered/);
      near(await drawn(made, options, first, new Vector2(0.5, 0.5)), colors.slice(0, 2));
      near(await draw(made, material, 2), colors.slice(0, 2));
      const again = textures.register(image(8, 8, colors[8]));
      near(await drawn(made, options, [...first, again], new Vector2(0.5, 0.5)), [...colors.slice(0, 2), colors[8]]);
      await end(made);
    });

    test("draws on after letting go of every texture", async () => {
      const made = await renderer(tableDevice);
      const textures = bindless(made, options);
      near(await drawn(made, options, [textures.register(image(4, 4, [255, 0, 0, 255]))], new Vector2(0.5, 0.5)), [[255, 0, 0, 255]]);
      // A 4² RGBA8 texture without mip levels.
      expect(textures.byteLength).toBe(64);
      textures.dispose();
      expect(textures.byteLength).toBe(0);
      near(await drawn(made, options, [textures.register(image(4, 4, [0, 255, 0, 255]))], new Vector2(0.5, 0.5)), [[0, 255, 0, 255]]);
      await end(made);
    });

    test("draws a frame whose later material registers textures as it compiles, after an earlier one drew", async () => {
      const made = await renderer(tableDevice);
      const textures = bindless(made, options);
      const first = textures.register(image(8, 8, [255, 0, 0, 255]));
      // As a merged mesh's material does: it registers its textures when the frame first compiles it.
      const late = new NodeMaterial();
      late.fragmentNode = Fn(() => vec4(textures.sample(uint(textures.register(image(8, 8, [0, 0, 255, 255]))), vec2(0.5))))();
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
  textures.register(image(4, 4, [0, 0, 0, 255]));
  textures.register(image(8, 8, [0, 0, 0, 255]));
  expect(() => textures.register(image(16, 16, [0, 0, 0, 255]))).toThrow(/beyond the 2 a shader may sample/);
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
