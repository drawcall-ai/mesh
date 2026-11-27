---
name: mesh
description: Merge a static three.js scene (primitives and loaded models with PBR materials and textures) into as few draw calls as possible with @drawcall/mesh's CachedMeshLoader, optionally baking ambient occlusion outdoors, or for a building's interior AO through its windows, a lamp lightmap and room reflections, for WebGPURenderer, cached with @drawcall/cache. Use when a static scene draws too many calls, holds too much texture memory, or needs baked AO or interior lighting; not for animated, skinned or individually culled and picked objects.
---

# @drawcall/mesh

`CachedMeshLoader` turns a static scene into a `MergedMesh`: a group with one mesh per draw. Every standard material lands in a material table that one draw reads per vertex, so a room, a building or a level of dozens of textured materials draws in one call, and its textures are compressed on the GPU as BC7 or ASTC blocks of a byte per texel. With `ao` it also bakes ambient occlusion, and with `interior` a building's indoor lighting (see Choose what to bake). It suits scenery that never moves. Merged objects cannot move, hide, be culled or be picked one by one, so keep those as ordinary meshes beside the merged mesh; three culls each draw as a whole, so split a large world, such as a town, into a load per area. It draws with `WebGPURenderer` on WebGPU only.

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

Add the `cache()` plugin from `@drawcall/cache/vite` to the app's Vite config: it merges each load in Node during development and builds, and pages read the result without running `source`. Write one literal load per scene, with `source` inline and importing what it uses dynamically, as the cache skill at `node_modules/@drawcall/cache/skills/cache/SKILL.md` explains; editing the source's modules, or a baking option, merges again. Under a Vite `base`, pass the cache's URL, as in ``new CachedMeshLoader(manager, { basePath: `${import.meta.env.BASE_URL}_cache/` })``. A page that misses merges the scene itself, and bakes its AO, on its own GPU; unwrapping the AO map then blocks its main thread for seconds on a building, so let the plugin warm loads with AO. `source` gets the loader's `LoadingManager`, which it may load the scene's files through.

## Build the source

Return the scene with its textures loaded: await the loaders, since the merge reads every texture once. In Node the source runs with the browser globals three's loaders need, but relative URLs resolve against no page; load public files through a `LoadingManager` whose URL modifier applies `publicURL` from `@drawcall/cache` to their paths, and passes `blob:` URLs through as they are, which textures embedded in a GLB load from:

```ts
manager.setURLModifier((url) => (url.startsWith("blob:") ? url : publicURL(new URL(url).pathname)));
```

glTF models load with `GLTFLoader` as they are, meshopt-compressed and quantized ones included. World transforms and draw ranges are baked in, and instanced meshes give a copy per instance. Hidden objects and materials are left out, and render order, layers, and a scene's background and environment do not carry over. Anything but plain static meshes, such as lines, LODs, skinned meshes, lights or cameras, is refused with an error that names it: add lights and cameras beside the merged mesh. An interior's point and spot lights are the exception, baked as its lamps. Faces of different materials that overlap in one plane z-fight once merged into one draw, where their order is no longer fixed: separate them in the model, such as by a millimetre.

What a material is decides its draw:

- `MeshStandardMaterial`, or `MeshStandardNodeMaterial` without nodes of its own, or a `MeshPhysicalMaterial` whose only physical features are its index of refraction and specular intensity and colour, as glTF exporters give, goes into the table with its colour, opacity, roughness, metalness, emission, normal scale and occlusion intensity, and with `map`, `normalMap` (tangent space), `emissiveMap`, `aoMap`, `roughnessMap` and `metalnessMap`. Occlusion, roughness and metalness pack into one texture, so those three maps must share one transform, sampler and whether they have mip levels. Each map keeps its own offset, repeat and rotation, its wrapping, filtering and anisotropy. Anything else on a material, such as other maps, maps on other uv sets, or custom nodes, is refused with an error that names it.
- Table materials that agree on pipeline state, such as side, transparency, blending, depth and alpha testing, and on which maps they have, share one draw, except that normal-mapped meshes with tangent attributes, as some glTF models have, draw apart, keeping their tangents. A draw samples only the maps its materials have, so plain materials, such as an untextured lawn, shade cheaply. Imported models are often double-sided, which costs a draw beside single-sided materials. Shadow flags never split a draw: each material casts and receives as the meshes that used it did. Prefer opaque materials, and keep alpha testing to the materials that need it, since each distinct state costs a draw. Transparent table materials of one state merge into one draw whose triangles blend in source order, without three's sorting of objects back to front, so keep transparent objects that overlap as ordinary meshes beside the merged mesh.
- Any other material without textures, such as a transmissive or coated `MeshPhysicalMaterial` for glass, is kept as it is in a draw of its own. Other materials with textures, and node and shader materials, are refused.

Textures are stretched to the smallest power-of-two square that holds them, never shrunk, so a 2048×1024 map stores as 2048². Without resource tables (see Draw it), each combination of size, colour space, mip levels and sampler needs a texture array of its own, and a shader samples only a few: keep a scene's textures to a few sizes and samplers, or the first draw fails.

## Choose what to bake

`{ source }` alone merges without baking. Then decide per load:

- **Outdoors, or any scene lit from outside it** (a building's exterior, a garden, a street): `ao: true`. AO darkens indirect light, from hemisphere lights and the environment, within `radius` of each point: contact shadows where parts meet ground them.
- **The inside of a building** (its rooms, floors, inner wall faces, furniture and lamps): load it apart from the outside, with `interior: true`. Give the outside load the walls' outer faces, reveals, sills and frames, the interior load the inner faces. The interior's AO is the share of each point's view that leaves through its openings, however far, so the sky's light dims deep in a room; glass and other transparent materials count as open. Its point and spot lights bake into a lightmap, direct light and one bounce with their shadows, and leave the scene. It reflects its own room in a cubemap rather than the scene's environment, which is the outside.
- **Neither suits** a scene that moves, or one whose AO or light is already in its textures: bake nothing.

The sun is never baked: a directional light with a shadow map lights both loads and shines through the windows. Light from outside does not bounce indoors, so by day a room is lit by the sky through its openings, the sun's patches and its lamps.

| Option | Default | What it trades |
| --- | --- | --- |
| `ao.radius` | 1 | How far occluders darken outdoors, in the scene's units: wider reaches farther, softer shadows. An interior takes none: its AO reaches out through its openings. |
| `ao.density` | 50 | Texels per unit on large surfaces, for AO and lamplight alike: sharper contact shadows and lamp shadows for a larger map. |
| `interior.lamps` | true | Bake the lamps; false leaves the source no lights to have. |
| `interior.reflections` | true | Reflect the room; false reflects nothing, saving the cubemap and its capture. |
| `interior.reflections.resolution` | 256 | The cubemap's face size: sharper reflections for more memory and a slower capture. |
| `interior.reflections.position` | the interior's centre | Where it is captured, in the source's space: put it in the room you show most. |
| `interior.reflections.box` | true | The box reflections are projected onto, `[min x, y, z, max x, y, z]` in the source's space, so that they line up with its walls; true takes the interior's bounds, which fit one room only; false reflects the room as if it were far away. |

A misspelt or out-of-range option fails the load with an error that names it. Baking options key the cache, so changing one bakes again; reflections are captured at runtime and do not.

Scale `radius` and `density` with the scene's units. The map grows with the area of surfaces near something that darkens them, and an interior's every lit surface, up to 8192 texels a side, past which the bake lowers the density, warning: a lower `density` keeps a large scene's map smaller. Give an outside scene its ground in the source: a house without one floats. Transparent materials and materials kept as they are neither occlude nor receive; alpha-tested ones occlude where alpha testing keeps them. A lamp needs room around it: light bounced off its own shade counts as from a quarter of a radius away, and the brightest 1 % of the lightmap clips.

On the merged mesh, `occlusion` reads the AO, for views of AO alone or shading of your own, and `aoIntensity` scales how much the materials apply. An interior's `lampIntensity` dims its baked lamps, 0 turning them off, and its `reflections` holds the probe: `update(renderer, scene)` captures the room again, such as when the light outside changes, and `intensity` scales it. The lightmap adds to the materials' light without AO, which darkens only the light from outside.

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

Each draw keeps its positions relative to its own centre, where its mesh sits: read `positionWorld` for shading by position, as `positionGeometry` matches neither the source nor the world.

## Draw it

The merged materials register their textures with the renderer that first draws them, which must be the only renderer drawing them, and the only renderer of its device. WebGPU resource tables, where the browser has them behind Chrome's unsafe-WebGPU flag, sample any number of textures; elsewhere textures share texture arrays. To use resource tables, create the renderer on a device from `bindlessDevice()`, and call `bindless(renderer, options)` before the first merged material compiles to choose otherwise; `bindless(renderer).byteLength` reports the texture memory they hold:

```ts
import { bindlessDevice } from "@drawcall/mesh";

const renderer = new WebGPURenderer({ device: await bindlessDevice() });
await renderer.init();
```

An opaque table draw of more than 256 triangles without alpha testing draws its depth first, from a child mesh with `renderOrder` -1, so that it shades each pixel once. The child follows the merged material's `positionNode` and cuts out where its `alphaTestNode` or `maskNode` does, so discard fragments through those rather than inside another node. On a device with resource tables, three's `BundleGroup` cannot draw. A renderer on a device of your own needs the texture compression its adapter has, BC or else ASTC, as three requests by itself. Dispose a merged mesh before its renderer.
