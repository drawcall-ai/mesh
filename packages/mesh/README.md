# @drawcall/mesh

Merge a static three.js scene into as few draw calls as possible, and bake, once, what it holds, as game engines do: its lamps and, where asked, what glows into a light map, direct and bounced, its reflection probes into box-projected cubemaps, and ambient occlusion, through which the scene's own sky lights it. Meshes are baked into world space and appended to one geometry per draw; every standard material becomes a row of a material table, which each vertex indexes, and its textures are sampled by handle, bindlessly. A scene of dozens of opaque PBR materials draws in one call, with its textures compressed for the GPU: it loads about as fast as its source, the compression at load buying a third or less of the texture memory. The merge runs once and is cached. `WebGPURenderer` only.

```sh
npm install @drawcall/mesh three @drawcall/cache
```

```ts
import { CachedMeshLoader } from "@drawcall/mesh";

const mesh = await new CachedMeshLoader().loadAsync({
  source: async () => {
    const { room } = await import("./room.ts");
    return room();
  },
  bake: { ao: true },
});
scene.add(mesh);
```

Add the [@drawcall/cache](https://github.com/drawcall-ai/cache) Vite plugin to the app. It finds every load in the app's source and merges it in Node during development and `vite build`, so pages read the merged mesh instead of building it.

The [mesh skill](https://github.com/drawcall-ai/mesh/blob/main/packages/mesh/skills/mesh/SKILL.md) covers what a source may contain, what merges into one draw, what to bake, and shading merged materials further. It also ships with the package at `skills/mesh/SKILL.md`.

The [house example](https://github.com/drawcall-ai/mesh/tree/main/examples/house) merges the Drawcall Market's suburban house, outside with AO in a garden of scanned glTF models and its rooms with baked lamps, AO that daylights them through their windows at any hour, and reflection probes, and compares it with the original; run it with `pnpm dev`. The [starship example](https://github.com/drawcall-ai/mesh/tree/main/examples/starship) merges a procedural starship over a planet, its plated hull under the star and its bridge and corridor lit by their lamps, screens and light strips.
