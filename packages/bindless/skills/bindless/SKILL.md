---
name: bindless
description: Sample many textures by handle in one three.js WebGPURenderer material with @drawcall/bindless, through WebGPU resource tables or a texture-array polyfill, from TSL. Use when one material or draw must read textures chosen per object, vertex or pixel, such as a material table of a merged mesh; not for materials that bind a few fixed textures.
---

# @drawcall/bindless

`bindless(renderer)` gives the renderer's bindless textures, which hand out a `uint` handle per registered texture and sample by handle in TSL. Handles are data, so a shader picks textures from storage buffers, attributes or uniforms, per pixel if need be, and one material draws with as many textures as it needs.

## Resource tables or texture arrays

WebGPU resource tables need a device feature that Chrome exposes as `chromium-experimental-sampling-resource-table` behind its unsafe-WebGPU flag, which three does not request. Create the renderer on a device from `bindlessDevice()`, which requests it and sets the device up with a resource table where the browser has one:

```ts
import { bindless, bindlessDevice } from "@drawcall/bindless";

const renderer = new WebGPURenderer({ device: await bindlessDevice() });
await renderer.init();
const textures = bindless(renderer);
```

A device has bindless textures for one renderer, for as long as it lives. On any other device, or with `bindless(renderer, { tables: false })`, textures share texture arrays. Handles and sampling are the same either way; results differ only where texture arrays stretch a texture (see Limits of texture arrays). On a device from `bindlessDevice()` that has resource tables, three's `BundleGroup` cannot draw at all, whatever `tables` says.

## Register, then compile

```ts
import { attribute, storage, uv } from "three/tsl";
import { StorageBufferAttribute } from "three/webgpu";

// A handle per map, picked per vertex by a `mapIndex` attribute of the geometry.
const handles = new StorageBufferAttribute(new Uint32Array(maps.map((map) => textures.register(map))), 1);
const handle = storage(handles, "uint", maps.length).toReadOnly().element(attribute("mapIndex", "uint"));
material.colorNode = textures.sample(handle, uv());
```

Treat handles as opaque and keep them only while registered, since a released handle may name another texture later. Register every texture before the first draw where you can: with texture arrays, a material compiled before a texture opened a new array samples it only once compiled again (`material.needsUpdate = true`).

## Limits of texture arrays

Each array costs one sampled texture and one sampler of the device's per-shader limits, which `bindlessDevice` raises to the adapter's, and textures share an array only when format, size, mip levels and sampler all match. Every other texture a fragment shader binds counts against `reserve`: the environment, each shadow-casting light's map and any textures of the material's own; raise `reserve` to that count, or the pipeline fails to compile. An array, once opened, counts until `dispose`, even when every texture in it was released. Give a group of textures one size and one sampler to keep them in one array; an uncompressed texture is stretched to the smallest power-of-two square that holds it, so sizes up to the same power of two share one.
