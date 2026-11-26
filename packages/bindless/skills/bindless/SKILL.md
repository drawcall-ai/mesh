---
name: bindless
description: Sample many textures by handle in one three.js WebGPURenderer material with @drawcall/bindless, through WebGPU resource tables or a texture-array polyfill, from TSL. Use when one material or draw must read textures chosen per object, vertex or pixel, such as a material table of a merged mesh; not for materials that bind a few fixed textures.
---

# @drawcall/bindless

`bindless(renderer)` gives the renderer's bindless textures, which hand out a `uint` handle per registered texture and sample by handle in TSL. Handles are data, so a shader picks textures from storage buffers, attributes or uniforms, per pixel if need be, and one material draws with as many textures as it needs.

## Resource tables or texture arrays

WebGPU resource tables need the `sampling-resource-table` device feature, which Chrome exposes as `chromium-experimental-sampling-resource-table` behind `chrome://flags/#enable-unsafe-webgpu`. three requests only the features it knows, so create the renderer on a device with every adapter feature:

```ts
import { bindless, bindlessDevice } from "@drawcall/bindless";

const renderer = new WebGPURenderer({ device: await bindlessDevice() });
await renderer.init();
const textures = bindless(renderer);
```

A device has bindless textures for one renderer, for as long as it lives. Call `bindless(renderer)` outside a render, before any material that samples it compiles, such as right after `renderer.init()`: with resource tables it sets up the passes three begins from then on, so a first call during a render, such as from a material being compiled, fails, and three reports it as an error building that material. Without the feature, or with `bindless(renderer, { tables: false })`, textures share texture arrays. Handles and sampling are the same either way, and results nearly so, since texture arrays stretch textures, as below. Draws with resource tables cannot run in render bundles.

## Register, then compile

Register a texture once it has loaded; the copy is independent of it, so dispose it afterwards unless something else draws it. Treat handles as opaque and keep them only while registered: `release` frees a texture, and its handle may name another one later.

A material samples the storage that exists when it compiles. With texture arrays, a texture of a new format, size or sampler opens a new array, which materials compiled earlier do not see until they compile again (`material.needsUpdate = true`). So register every texture before the first draw where you can, which also keeps arrays free of unused layers.

## Limits of texture arrays

Each array costs one sampled texture and one sampler of the device's per-shader limits, 16 unless the device asked for more, as `bindlessDevice` does, and textures share an array only when format, size and sampler all match. Raise `reserve` when a material binds more textures of its own than shadow maps and an environment, or its pipeline fails to compile. An array, once opened, counts until `dispose`, even when every texture in it was released. Give a group of textures one size and one sampler to keep them in one array: uncompressed ones are stretched to power-of-two squares, so sizes up to the same power of two share one, while compressed ones share only with identical sizes. Sampling works in fragment shaders only.
