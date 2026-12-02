# @drawcall/mesh

Merge a static three.js scene into as few draw calls as possible, and bake once what it holds, as game engines do: its lamps and, where asked, what glows into a light map, its reflection probes into cubemaps, and ambient occlusion through which the scene's own sky lights it. Every standard material becomes a row of a material table, its textures compressed for the GPU and sampled bindlessly, so a scene of dozens of textured materials draws in one call. The merge runs once and is cached. `WebGPURenderer` only.

```sh
npm install @drawcall/mesh three @drawcall/cache
npm install -D @drawcall/webgpu sharp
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

Add the [@drawcall/cache](https://github.com/drawcall-ai/cache) Vite plugin to the app. It finds every load in the app's source and merges it in Node, through `@drawcall/webgpu` and `sharp`, during development and `vite build`, so pages read the merged mesh instead of building it.

The [mesh skill](https://github.com/drawcall-ai/mesh/blob/main/packages/mesh/skills/mesh/SKILL.md), which ships with the package at `skills/mesh/SKILL.md`, covers what a source may contain, what merges into one draw, what to bake, and shading merged materials further.
