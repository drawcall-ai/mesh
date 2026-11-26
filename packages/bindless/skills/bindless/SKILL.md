---
name: bindless
description: Sample many textures by handle in one three.js WebGPURenderer material with @drawcall/bindless, through WebGPU resource tables or a texture-array polyfill, from TSL. Use when one material or draw must read textures chosen per object, vertex or pixel, such as a material table of a merged mesh; not for materials that bind a few fixed textures.
---

# @drawcall/bindless

`bindless(renderer)` gives the renderer's bindless textures: `register` copies a texture into GPU memory of its own and returns a handle, a `uint`, and `sample(handle, uv)` reads the texture a handle names in TSL. Handles are data, so a shader picks textures from storage buffers, attributes or uniforms, per pixel if need be, and one material draws with as many textures as it needs.

## Resource tables or texture arrays

WebGPU resource tables need the `sampling-resource-table` device feature, which Chrome exposes as `chromium-experimental-sampling-resource-table` behind `chrome://flags/#enable-unsafe-webgpu`. three requests only the features it knows, so create the renderer on a device with every adapter feature:

```ts
import { bindless, bindlessDevice } from "@drawcall/bindless";

const renderer = new WebGPURenderer({ device: await bindlessDevice() });
await renderer.init();
const textures = bindless(renderer);
```

Without the feature, or with `bindless(renderer, { tables: false })`, textures share texture arrays. Handles, sampling and results are the same either way, and `textures.tables` says which is in use. The first call on a device configures its textures; later calls return them. Draws with resource tables cannot run in render bundles.

## Register, then compile

Register a texture once it has loaded; the copy is independent of it, so dispose it afterwards unless something else draws it. Treat handles as opaque and keep them only while registered: `release` frees a texture, and its handle may name another one later.

A material samples the storage that exists when it compiles. With texture arrays, a texture of a new format, size or sampler opens a new array, which materials compiled earlier do not see until they compile again (`material.needsUpdate = true`). So register every texture before the first draw where you can. That also lets each array shrink to the textures it holds when it is first sampled.

## Limits of texture arrays

Each array costs one sampled texture and one sampler of the fragment shader's 16, and textures share an array only when format, size and sampler all match. `reserve` (4 by default) keeps slots free for shadow maps, the environment and the material's other textures; raise it when a material binds more, or registering fails. Uncompressed textures are stretched to power-of-two squares with every mip level, so give a group of textures one size and one sampler to keep them in one array. Compressed textures keep their size and levels, so only identical ones share an array. Sampling works in fragment shaders only.
