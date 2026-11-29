# mesh

Draw a static three.js scene in as few draw calls as possible, with its lighting baked in as game engines do. [@drawcall/mesh](packages/mesh) is the published package; [merge](packages/merge), which builds the merged mesh and its material table, [bake](packages/bake), which bakes light and AO over it, and [bindless](packages/bindless), which samples textures by handle, are internal packages bundled into it.

The [house example](examples/house), `pnpm dev`, merges a suburban house in a garden of scanned models and compares it with the original; the [starship example](examples/starship), `pnpm dev:starship`, a starship built from primitives. `pnpm check` builds, typechecks and tests.
