# @drawcall/mesh

Merge a static three.js scene into as few draw calls as possible. Meshes are baked into world space and appended to one geometry; every standard material becomes a row of a material table, which each vertex indexes, and its textures are sampled by handle through [@drawcall/bindless](https://github.com/drawcall-ai/mesh/tree/main/packages/bindless). A scene of dozens of opaque PBR materials draws in one call, with its textures as BC7 or ASTC blocks of a byte per texel. The merge runs once and is cached. `WebGPURenderer` only.

```sh
npm install @drawcall/mesh @drawcall/bindless three @drawcall/cache
```

```ts
import { CachedMergedMeshLoader } from "@drawcall/mesh";

const merged = await new CachedMergedMeshLoader().loadAsync({
  source: async () => {
    const { room } = await import("./room.ts");
    return room();
  },
});
scene.add(merged);
```

Add the [@drawcall/cache](https://github.com/drawcall-ai/cache) Vite plugin to the app. It finds every load in the app's source and merges it in Node during development and `vite build`, so pages read the merged mesh instead of building it.

The [mesh skill](https://github.com/drawcall-ai/mesh/blob/main/packages/mesh/skills/mesh/SKILL.md) covers what a source may contain, what merges into one draw, and shading merged materials further. It also ships with the package at `skills/mesh/SKILL.md`.

The [house example](https://github.com/drawcall-ai/mesh/tree/main/examples/house) merges the Drawcall Market's suburban house and compares it with the original; run it with `pnpm dev`.
