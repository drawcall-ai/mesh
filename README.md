# mesh

Draw a static three.js scene in as few draw calls as possible. Two packages for three.js `WebGPURenderer`:

- [@drawcall/mesh](packages/mesh) merges a scene of primitives and models into one draw per pipeline state, with its standard materials' factors in a table and their textures as GPU blocks, cached with [@drawcall/cache](https://github.com/drawcall-ai/cache).
- [@drawcall/bindless](packages/bindless) samples any registered texture by a handle in one shader, through WebGPU resource tables on a device from `bindlessDevice()` where the browser has them, and texture arrays elsewhere.

The [house example](examples/house) merges the Drawcall Market's suburban house and compares it with the original; run it with `pnpm dev`.
