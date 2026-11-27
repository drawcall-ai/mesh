---
name: mesh
description: Merge a static three.js scene (primitives and loaded models with PBR materials and textures) into as few draw calls as possible with @drawcall/mesh's CachedMeshLoader, optionally baking ambient occlusion, for WebGPURenderer, cached with @drawcall/cache. Use when a static scene draws too many calls, holds too much texture memory, or needs baked AO; not for animated, skinned or individually culled and picked objects.
---

# @drawcall/mesh

`CachedMeshLoader` turns a static scene into a `MergedMesh`: a group with one mesh per draw. Every standard material lands in a material table that one draw reads per vertex, so a room, a building or a level of dozens of textured materials draws in one call, and its textures are compressed on the GPU as BC7 or ASTC blocks of a byte per texel. With `ao`, it also bakes ambient occlusion over the merged geometry, which the merged materials apply to indirect light. It suits scenery that never moves. Merged objects cannot move, hide, be culled or be picked one by one, so keep those as ordinary meshes beside the merged mesh; three culls each draw as a whole, so split a large world, such as a town, into a load per area. It draws with `WebGPURenderer` on WebGPU only.

## Write the load

```ts
import { CachedMeshLoader } from "@drawcall/mesh";

const merged = await new CachedMeshLoader().loadAsync({
  source: async () => {
    const { house } = await import("./house.ts");
    return house();
  },
  ao: true,
});
scene.add(merged);
```

Add the `cache()` plugin from `@drawcall/cache/vite` to the app's Vite config: it merges each load in Node during development and builds, and pages read the result without running `source`. Write one literal load per scene, with `source` inline and importing what it uses dynamically, as the cache skill at `node_modules/@drawcall/cache/skills/cache/SKILL.md` explains; editing the source's modules, or the `ao` option, merges again. Under a Vite `base`, pass the cache's URL, as in ``new CachedMeshLoader(manager, { basePath: `${import.meta.env.BASE_URL}_cache/` })``. Load texture files through three's loaders and use them unchanged, such as a WebP or JPEG as a material's `map`: the cache then stores the file as it is rather than encoding it again. A page that misses merges the scene itself, and bakes its AO, on its own GPU; unwrapping the AO map then blocks its main thread for seconds on a building, so let the plugin warm loads with AO. `source` gets the loader's `LoadingManager`, which it may load the scene's files through.

## Build the source

Return the scene with its textures loaded: await the loaders, since the merge reads every texture once. In Node the source runs with the browser globals three's loaders need, but relative URLs resolve against no page; load public files through a `LoadingManager` whose URL modifier applies `publicURL` from `@drawcall/cache` to their paths, and passes `blob:` URLs through as they are, which textures embedded in a GLB load from:

```ts
manager.setURLModifier((url) => (url.startsWith("blob:") ? url : publicURL(new URL(url).pathname)));
```

glTF models load with `GLTFLoader` as they are, meshopt-compressed and quantized ones included. World transforms and draw ranges are baked in, and instanced meshes give a copy per instance. Hidden objects and materials are left out, and render order, layers, and a scene's background and environment do not carry over. Anything but plain static meshes, such as lines, LODs, skinned meshes, lights or cameras, is refused with an error that names it: add lights and cameras beside the merged mesh. Faces of different materials that overlap in one plane z-fight once merged into one draw, where their order is no longer fixed: separate them in the model, such as by a millimetre.

What a material is decides its draw:

- `MeshStandardMaterial`, or `MeshStandardNodeMaterial` without nodes of its own, or a `MeshPhysicalMaterial` whose only physical features are its index of refraction and specular intensity and colour, as glTF exporters give, goes into the table with its colour, opacity, roughness, metalness, emission, normal scale and occlusion intensity, and with `map`, `normalMap` (tangent space), `emissiveMap`, `aoMap`, `roughnessMap` and `metalnessMap`. Occlusion, roughness and metalness pack into one texture, so those three maps must share one transform, sampler and whether they have mip levels. Each map keeps its own offset, repeat and rotation, its wrapping, filtering and anisotropy. Anything else on a material, such as other maps, maps on other uv sets, or custom nodes, is refused with an error that names it.
- Table materials that agree on pipeline state, such as side, transparency, blending, depth and alpha testing, and on which maps they have, share one draw, except that normal-mapped meshes with tangent attributes, as some glTF models have, draw apart, keeping their tangents. A draw samples only the maps its materials have, so plain materials, such as an untextured lawn, shade cheaply. Imported models are often double-sided, which costs a draw beside single-sided materials. Shadow flags never split a draw: each material casts and receives as the meshes that used it did. Prefer opaque materials, and keep alpha testing to the materials that need it, since each distinct state costs a draw. Transparent table materials of one state merge into one draw whose triangles blend in source order, without three's sorting of objects back to front, so keep transparent objects that overlap as ordinary meshes beside the merged mesh.
- Any other material without textures, such as a transmissive or coated `MeshPhysicalMaterial` for glass, is kept as it is in a draw of its own. Other materials with textures, and node and shader materials, are refused.

Textures are stretched to the smallest power-of-two square that holds them, never shrunk, so a 2048×1024 map stores as 2048². Without resource tables (see Draw it), each combination of size, colour space, mip levels and sampler needs a texture array of its own, and a shader samples only a few: keep a scene's textures to a few sizes and samplers, or the first draw fails.

## Bake ambient occlusion

`ao` bakes ambient occlusion among the scene's opaque triangles over the merged mesh. Use it for static scenes that have no AO of their own, such as buildings and rooms modelled in code, kitbashed from parts or set with imported models: contact shadows where parts meet ground them. Any geometry works, open or closed, overlapping or not, coarse walls beside finely tessellated scans. Transparent materials and materials kept as they are neither occlude nor receive AO; alpha-tested ones occlude where alpha testing keeps them.

AO darkens only indirect light, from hemisphere lights and the environment, the way three applies an `aoMap`: a scene lit mostly by a strong sun shows little of it, so give the sky and environment light a fair share. Scale `radius` and `density` with the scene's units: `density` is AO texels per unit on large surfaces. The AO map grows with the area of the surfaces near something that darkens them, up to 8192 texels a side, past which the bake lowers the density, warning, which softens their contact shadows: a lower `density` keeps a large scene's map smaller. Give the scene its ground in the source: a house without one floats, with no contact shadow along its base.

`occlusion` on the merged mesh reads the AO, for views of AO alone or shading of your own, and `aoIntensity` scales how much of it the materials apply, such as 0 to compare without it.

## Shade merged materials

A table holds factors and textures, not nodes, so procedural shading has to be added after merging. Keep its parameters in the source material's `userData`, which must be JSON, and remove the nodes. The merged mesh lists each table material's `name` and `userData` by material ID, and the `materialId` node gives that ID per vertex. A node added to a merged material runs for every fragment of every table material it draws, so gate an expensive one on its material's parameter with `If`, which the fragments of other materials skip. The fragments that take it still pay its full cost, so keep such nodes few and cheap.

```ts
import { MergedMaterial, materialId } from "@drawcall/mesh";
import { Fn, If, uniformArray, vec3, vec4 } from "three/tsl";
import { Mesh } from "three/webgpu";

const strength = uniformArray<"float">(
  merged.materials.map((m) => Number(m.userData.weather ?? 0)),
  "float",
).element(materialId);
const grime = Fn(() => {
  const tint = vec3(1).toVar();
  // Your own, costly shading of the weathering, for the materials that have it.
  If(strength.greaterThan(0), () => {
    tint.assign(weathering(strength));
  });
  return vec4(tint, 1);
})();
merged.traverse((node) => {
  if (node instanceof Mesh && node.material instanceof MergedMaterial) node.material.colorNode = node.material.colorNode.mul(grime);
});
```

Positions are in world space. Nodes that read `positionGeometry` see world positions, which match the source only where its meshes sat at the origin.

## Draw it

The merged materials register their textures with the renderer that first draws them, which must be the only renderer drawing them, and the only renderer of its device. WebGPU resource tables, where the browser has them behind Chrome's unsafe-WebGPU flag, sample any number of textures; elsewhere textures share texture arrays. To use resource tables, create the renderer on a device from `bindlessDevice()`, and call `bindless(renderer, options)` before the first merged material compiles to choose otherwise; `bindless(renderer).byteLength` reports the texture memory they hold:

```ts
import { bindlessDevice } from "@drawcall/mesh";

const renderer = new WebGPURenderer({ device: await bindlessDevice() });
await renderer.init();
```

Each opaque table draw without alpha testing draws its depth first, from a child mesh with `renderOrder` -1, so that it shades each pixel once. The child follows the merged material's `positionNode` and cuts out where its `alphaTestNode` or `maskNode` does, so discard fragments through those rather than inside another node. On a device with resource tables, three's `BundleGroup` cannot draw. A renderer on a device of your own needs the texture compression its adapter has, BC or else ASTC, as three requests by itself. Dispose a merged mesh before its renderer.
