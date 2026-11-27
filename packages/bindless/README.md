# @drawcall/bindless

Bindless textures for three.js `WebGPURenderer` and TSL. Register textures for handles, store the handles wherever a shader can read them, and sample by handle: one material draws with as many textures as it needs. Where the browser has WebGPU resource tables and the renderer runs on a device from `bindlessDevice()`, a handle indexes one; elsewhere textures share texture arrays grouped by format, size, mip levels and sampler, and the same handle picks the array and layer.

```sh
npm install @drawcall/bindless three
```

```ts
import { bindless } from "@drawcall/bindless";

const textures = bindless(renderer);
const handle = textures.register(brickTexture);
material.colorNode = textures.sample(uniform(handle, "uint"), uv());
```

The [bindless skill](https://github.com/drawcall-ai/mesh/blob/main/packages/bindless/skills/bindless/SKILL.md) covers enabling resource tables, where to keep handles, and the limits of texture arrays. It also ships with the package at `skills/bindless/SKILL.md`.
