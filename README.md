# mesh

Draw a static three.js scene in as few draw calls as possible, with its lighting baked in as game engines do. [@drawcall/mesh](packages/mesh) is the published package; [merge](packages/merge), which builds the merged mesh and its material table, [bake](packages/bake), which bakes light and AO over it, and [bindless](packages/bindless), which samples textures by handle, are internal packages bundled into it.

The [house example](examples/house), `pnpm dev`, merges a suburban house in a garden of scanned models and compares it with the original; the [starship example](examples/starship), `pnpm dev:starship`, a starship built from primitives; the [street example](examples/street), `pnpm dev:street`, draws 128 of the merged house as levels of detail with [@drawcall/lod](https://github.com/drawcall-ai/lod). `pnpm check` builds, typechecks and tests. The examples run at [drawcall-ai.github.io/mesh](https://drawcall-ai.github.io/mesh/).

Each push to `main` is checked, deploys the examples to GitHub Pages, and publishes @drawcall/mesh when `packages/mesh/package.json` holds a version npm lacks. The Pages build reads the examples' bakes from their Drawcall project, where local builds store them while signed in with `npx drawcall auth login`, since the runner has no GPU to bake on.
