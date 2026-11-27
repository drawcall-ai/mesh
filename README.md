# mesh

Draw a static three.js scene in as few draw calls as possible, with its light baked into it if you like: ambient occlusion outside, and for a building's inside the sky light through its windows and its lamps' light, with reflections of its rooms. [@drawcall/mesh](packages/mesh) merges a scene of primitives and models into one draw per pipeline state for three.js `WebGPURenderer`, with its standard materials' factors in a table and their textures as GPU blocks sampled bindlessly, and caches the result with [@drawcall/cache](https://github.com/drawcall-ai/cache).

The repository's other packages are internal and bundled into @drawcall/mesh: [merge](packages/merge) builds the merged mesh and its material table, [bake](packages/bake) bakes AO and light over merged geometry, and [bindless](packages/bindless) samples textures by handle through WebGPU resource tables or texture arrays.

The [house example](examples/house) merges the Drawcall Market's suburban house, outside with AO in a garden of scanned glTF models and its rooms with baked light, and compares it with the original; run it with `pnpm dev`.
