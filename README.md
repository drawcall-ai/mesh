# mesh

Draw a static three.js scene in as few draw calls as possible, with what it holds baked into it, as game engines do: its lamps into a light map, its reflection probes into cubemaps, and ambient occlusion, through which the scene's own sky lights it. [@drawcall/mesh](packages/mesh) merges a scene of primitives and models into one draw per pipeline state for three.js `WebGPURenderer`, with its standard materials' factors in a table and their textures as GPU blocks sampled bindlessly, and caches the result with [@drawcall/cache](https://github.com/drawcall-ai/cache).

The repository's other packages are internal and bundled into @drawcall/mesh: [merge](packages/merge) builds the merged mesh and its material table, [bake](packages/bake) bakes light and AO over merged geometry, and [bindless](packages/bindless) samples textures by handle through WebGPU resource tables or texture arrays.

The [house example](examples/house) merges the Drawcall Market's suburban house, outside with AO in a garden of scanned glTF models and its rooms with baked lamps, AO that daylights them through their windows at any hour, and reflection probes, and compares it with the original; run it with `pnpm dev`.
