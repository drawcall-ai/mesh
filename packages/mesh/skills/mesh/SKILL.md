---
name: mesh
description: Merge a static three.js scene (primitives and loaded models with PBR materials and textures) into as few draw calls as possible with @drawcall/mesh's CachedMergedMeshLoader, for WebGPURenderer, cached with @drawcall/cache. Use when a static scene draws too many calls or holds too much texture memory; not for animated, skinned or individually culled and picked objects.
---

# @drawcall/mesh

`CachedMergedMeshLoader` turns a static scene into a `MergedMesh`: a group with one mesh per draw. Every standard material lands in a material table that one draw reads per vertex, so a room, a building or a level of dozens of textured materials draws in one call, and its textures are stored as BC7 or ASTC blocks of a byte per texel. It suits scenery that never moves. Merged objects cannot move, hide, be culled or be picked one by one, so keep those as ordinary meshes beside the merged mesh. It draws with `WebGPURenderer` on WebGPU only.

## Write the load

```ts
import { CachedMergedMeshLoader } from "@drawcall/mesh";

const merged = await new CachedMergedMeshLoader().loadAsync({
  source: async () => {
    const { house } = await import("./house.ts");
    return house();
  },
});
scene.add(merged);
```

Add the `cache()` plugin from `@drawcall/cache/vite` to the app's Vite config: it merges each load in Node during development and builds, and pages read the result without running `source`. Write one literal load per scene, with `source` inline and importing what it uses dynamically, as the cache skill at `node_modules/@drawcall/cache/skills/cache/SKILL.md` explains; editing the source's modules merges again. Under a Vite `base`, pass the cache's URL, as in ``new CachedMergedMeshLoader({ basePath: `${import.meta.env.BASE_URL}_cache/` })``. Node stores the scene once per block format, and a page reads only the one its GPU samples, so an entry costs about a byte per texel of its textures, gzipped. A page that misses merges the scene itself, on its own GPU.

## Build the source

Return the scene with its textures loaded: await the loaders, since the merge reads every texture once, and return objects nothing else draws, since the merge disposes them. In Node the source runs with the browser globals three's loaders need, but relative URLs resolve against no page; load public files through a `LoadingManager` whose URL modifier applies `publicURL` from `@drawcall/cache` to their paths. World transforms and draw ranges are baked in, and instanced meshes give a copy per instance. Hidden objects and materials are left out. Anything but plain static meshes, such as lines, LODs, skinned meshes, lights or cameras, is refused with an error that names it: add lights and cameras beside the merged mesh.

What a material is decides its draw:

- `MeshStandardMaterial`, or `MeshStandardNodeMaterial` without nodes of its own, goes into the table with its colour, opacity, roughness, metalness, emission, normal scale and occlusion intensity, and with `map`, `normalMap` (tangent space), `emissiveMap`, `aoMap`, `roughnessMap` and `metalnessMap`. Occlusion, roughness and metalness pack into one texture, so those three maps must share one transform and sampler. Each map keeps its own offset, repeat and rotation, its wrapping, filtering and anisotropy. Anything else on a material, such as other maps, maps on other uv sets, or custom nodes, is refused with an error that names it.
- Table materials that agree on pipeline state, such as transparency, blending, depth and alpha testing, and on `envMapIntensity`, share one draw, except that normal-mapped meshes with tangent attributes, as some glTF models have, draw apart, keeping their tangents. Side and shadow flags never split a draw: double-sided faces are added both ways, and each material casts and receives as the meshes that used it did. Prefer opaque materials, and keep alpha testing to the materials that need it, since each distinct state costs a draw. Transparent table materials of one state merge into one draw whose triangles blend in source order, without three's sorting of objects back to front, so keep transparent objects that overlap as ordinary meshes beside the merged mesh.
- Any other material without textures, such as a transparent `MeshPhysicalMaterial` for glass, is kept as it is in a draw of its own. Other materials with textures, and node and shader materials, are refused.

Textures are stretched to the smallest power-of-two square that holds them, never shrunk, so a 2048×1024 map stores as 2048². Where the browser has no resource tables, each combination of size, colour space and sampler needs a texture array of its own, and a shader samples only a few, as the bindless skill explains: keep a scene's textures to a few sizes and samplers, or the first draw fails.

## Shade merged materials

A table holds factors and textures, not nodes, so procedural shading has to be added after merging. Keep its parameters in the source material's `userData`, which must be JSON, and remove the nodes. The merged mesh lists each table material's `name` and `userData` by material ID, and the `materialId` node gives that ID per vertex:

```ts
import { MergedMaterial, materialId } from "@drawcall/mesh";
import { mix, uniformArray, vec3, vec4 } from "three/tsl";
import { Mesh, type Node } from "three/webgpu";

// Your own shading of a material's weathering strength, here a plain darkening.
const grime = (strength: Node<"float">) => mix(vec3(1), vec3(0.5, 0.45, 0.37), strength);
const strength = uniformArray<"float">(
  merged.materials.map((m) => Number(m.userData.weather ?? 0)),
  "float",
).element(materialId);
merged.traverse((node) => {
  if (node instanceof Mesh && node.material instanceof MergedMaterial) node.material.colorNode = node.material.colorNode.mul(vec4(grime(strength), 1));
});
```

Positions are in world space. Nodes that read `positionGeometry` see world positions, which match the source only where its meshes sat at the origin.

## Draw it

The merged materials register their textures with the bindless textures of the renderer that first draws them, which must be the only renderer drawing them, and the only renderer of its device. To sample through WebGPU resource tables where the browser has them, create the renderer on a device with them and call `bindless(renderer)` before the first render, as the bindless skill at `node_modules/@drawcall/bindless/skills/bindless/SKILL.md` describes: without that call, the first compile on such a device fails and three draws a default material. A renderer whose device has no resource tables samples through texture arrays, with or without the call. Call `dispose()` on the merged mesh, before disposing the renderer's bindless textures, to free its geometry and textures; texture arrays keep their memory for the next textures registered until the bindless textures are disposed.
