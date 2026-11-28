---
name: mesh
description: Merge a static three.js scene (primitives and loaded models with PBR materials and textures) into as few draw calls as possible with @drawcall/mesh's CachedMeshLoader, optionally baking light: ambient occlusion outdoors, or for a building's inside the sky's light through its windows, its lamps' light and reflections of its rooms, for WebGPURenderer, cached with @drawcall/cache. Use when a static scene draws too many calls, holds too much texture memory, or needs baked AO or indoor lighting; not for animated, skinned or individually culled and picked objects.
---

# @drawcall/mesh

`CachedMeshLoader` turns a static scene into a `MergedMesh`: a group with one mesh per draw. Every standard material lands in a material table that one draw reads per vertex, so a room, a building or a level of dozens of textured materials draws in one call, and its textures are compressed on the GPU as BC7 or ASTC blocks of a byte per texel. A merged scene loads about as fast as its source, the compression at load buying a third or less of its texture memory, and draws far cheaper. With `bake` it also bakes light over it (see Choose what to bake). It suits scenery that never moves. Merged objects cannot move, hide, be culled or be picked one by one, so keep those as ordinary meshes beside the merged mesh; three culls each draw as a whole, so split a large world, such as a town, into a load per area. It draws with `WebGPURenderer` on WebGPU only.

## Write the load

```ts
import { CachedMeshLoader } from "@drawcall/mesh";

const merged = await new CachedMeshLoader().loadAsync({
  source: async () => {
    const { house } = await import("./house.ts");
    return house();
  },
  bake: { outside: true },
});
scene.add(merged);
```

Add the `cache()` plugin from `@drawcall/cache/vite` to the app's Vite config: it merges each load in Node during development and builds, and pages read the result without running `source`. Write one literal load per scene, with `source` inline and importing what it uses dynamically, as the cache skill at `node_modules/@drawcall/cache/skills/cache/SKILL.md` explains; editing the source's modules, or the `bake` option, merges again. Under a Vite `base`, pass the cache's URL, as in ``new CachedMeshLoader(manager, { basePath: `${import.meta.env.BASE_URL}_cache/` })``. A page that misses merges and bakes the scene itself on its own GPU: for a house in its garden, outside and in, that takes most of a minute on a desktop GPU, the main thread blocked for seconds at a time while the baked maps unwrap and fill, so let the plugin warm loads that bake. `source` gets the loader's `LoadingManager`, which it may load the scene's files through.

## Build the source

Return the scene with its textures loaded: await the loaders, since the merge reads every texture once. In Node the source runs with the browser globals three's loaders need, but relative URLs resolve against no page; load public files through a `LoadingManager` whose URL modifier applies `publicURL` from `@drawcall/cache` to their paths, and passes `blob:` URLs through as they are, which textures embedded in a GLB load from:

```ts
manager.setURLModifier((url) => (url.startsWith("blob:") ? url : publicURL(new URL(url).pathname)));
```

glTF models load with `GLTFLoader` as they are, meshopt-compressed and quantized ones included. World transforms and draw ranges are baked in, and instanced meshes give a copy per instance. Hidden objects and materials are left out, and render order, layers, and a scene's background and environment do not carry over. Anything but plain static meshes, such as lines, LODs, skinned meshes, lights or cameras, is refused with an error that names it: add lights and cameras beside the merged mesh. A baked inside's point and spot lights are the exception, baked as its lamps. Faces of different materials that overlap in one plane z-fight once merged into one draw, where their order is no longer fixed: separate them in the model, such as by a millimetre.

What a material is decides its draw:

- `MeshStandardMaterial`, or `MeshStandardNodeMaterial` without nodes of its own, or a `MeshPhysicalMaterial` whose only physical features are its index of refraction and specular intensity and colour, as glTF exporters give, goes into the table with its colour, opacity, roughness, metalness, emission, normal scale and occlusion intensity, and with `map`, `normalMap` (tangent space), `emissiveMap`, `aoMap`, `roughnessMap` and `metalnessMap`. Occlusion, roughness and metalness pack into one texture, so those three maps must share one transform, sampler and whether they have mip levels. Each map keeps its own offset, repeat and rotation, its wrapping, filtering and anisotropy. Anything else on a material, such as other maps, maps on other uv sets, an `envMapIntensity` other than 1, or custom nodes, is refused with an error that names it.
- Table materials that agree on pipeline state, such as side, transparency, blending, depth and alpha testing, and on which maps they have, share one draw, except that normal-mapped meshes with tangent attributes, as some glTF models have, draw apart, keeping their tangents. A draw samples only the maps its materials have, so plain materials, such as an untextured lawn, shade cheaply. Imported models are often double-sided, which costs a draw beside single-sided materials. Shadow flags never split a draw: each material casts and receives as the meshes that used it did. Prefer opaque materials, and keep alpha testing to the materials that need it, since each distinct state costs a draw. Transparent table materials of one state merge into one draw whose triangles blend in source order, without three's sorting of objects back to front, so keep transparent objects that overlap as ordinary meshes beside the merged mesh.
- Any other material without textures, such as a transmissive or coated `MeshPhysicalMaterial` for glass, is kept as it is in a draw of its own. Other materials with textures, and node and shader materials, are refused.

Textures are stretched to the smallest power-of-two square that holds them, never shrunk, so a 2048×1024 map stores as 2048². Without resource tables (see Draw it), each combination of size, colour space, mip levels and sampler needs a texture array of its own, and a shader samples only a few: keep a scene's textures to a few sizes and samplers, or the first draw fails.

## Choose what to bake

`{ source }` alone merges without baking. Then decide per load:

- **Outdoors, or any scene lit from outside it** (a building's exterior, a garden, a street): `bake: { outside: true }`. AO darkens indirect light, from hemisphere lights and the environment, within `radius` metres of each point: contact shadows where parts meet ground them.
- **The inside of a building**: load it apart from the outside with `bake: { inside: true }`, the whole building's inside in one load, since doors between rooms are not openings. Split the building by which side a face is seen from, for walls and windows alike: faces seen from inside, the walls' inner faces and the room sides of window and door frames, sills and reveals, go to the inside load; faces seen from outside go to the outside load. The inside takes no light from the scene's ambient lights or environment. It bakes the share of the sky's light reaching each point through the openings, directly and off its surfaces by their colour, which `skyLight` scales at runtime: set it from the sky that windows see, mostly near the horizon, such as the sky's horizon colour times its irradiance. Glass and other transparent materials count as open. Its point and spot lights bake into the same map, direct light with soft shadows as wide as a light's `userData.size`, and bounced, and leave the scene; `lampIntensity` dims them and its emissive materials, their shades. Emissive surfaces glow but light nothing: give whatever should shed light a point or spot light. `reflect(captures)` then reflects its rooms rather than the outside: give each room its box, from the plan the source was built from, and a `position` to capture it from at eye height away from its lamps, whose light up close would show in every reflection of the room.
- **Neither suits** a scene that moves, or one whose AO or light is already in its textures: bake nothing.

The sun is never baked: a directional light with a shadow map lights both loads and shines through the windows, but the light of its patches on the floor does not bounce, so a sunlit room is darker than a real one. Its shadows need the rooms closed where the two loads meet: let the inside's walls, floors and ceilings cast shadows, and give outer walls that are a single face `shadowSide: DoubleSide`, or the sun shows through their seams. Lamplight does not leave the inside. Give the sky, the lamps and what glows one scale, as real light has: if the sky's intensity `S` stands for sky light of about 10 000 lux, a lamp of `C` candela takes `C × S / 10 000`, so a 60 W bulb, about 60 candela, under a sky of 1 takes 0.006, and an emissive surface of `L` cd/m² takes an emissive intensity of `L × S / 10 000`, a lamp shade lit by that bulb about 850 cd/m². Then daylight outshines lamps indoors and lamps rule at night. Light the outside with one sky, a gradient drawn as the background and, prefiltered, set as the environment, so that what lights a surface is what it reflects; a studio environment such as `RoomEnvironment` outdoors, or a hemisphere light on top of an environment, lights it twice and washes it out. Give the sun about four times the sky's irradiance, for a clear day's shadows, short of its real tenfold, which would wash out its patches on the floor of a room exposed for the sky's light through its windows, and a shadow `normalBias` of about two shadow-map texels, or sunlit surfaces shadow themselves in stripes that crawl as the camera moves. Toward sunset, turn the sun orange and fade it over its last few degrees, and warm the horizon round it. Keep the sky blue overhead and pale at the horizon, which keeps shadows cool. At night tint the sky blue at an unchanged luminance and set its brightness through its intensity, and adapt the outdoor exposure to the outdoor light alone, not to the lamps indoors. Set the camera's exposure from the light level where it stands, about 15 times the outside's in a room by day and higher in a lamp-lit room at night, but adapt it only part of the way, as auto exposure does, so that dusk and night still look darker, and clamp its range indoors to about 7 stops past its daytime value, so that an unlit room at night stays dark rather than showing its windows as a day sky.

For a scene in centimetres or inches, give its `unit`: every distance and density is in metres. Each reflection capture is a cubemap, all of them sharing one texture its materials bind however many rooms there are, captured one a frame from the first frame drawn, and again after `reflections.update()`, such as when the light changes; `reflect(captures, { resolution })` sharpens them all at more memory. A misspelt or misplaced option fails the load with an error that names it. Baking options key the cache, so changing one bakes again; reflections are made at runtime and do not.

Meshes of small triangles, such as scans, take their baked values at their vertices; meshes of larger ones take texels of the map, which grows with their area. A vast surface, such as a field, costs map memory for little: give it a load of its own with a lower `density`. Give an outside scene its ground in the source: a house without one floats. Transparent materials and materials kept as they are neither occlude nor receive; alpha-tested ones occlude where alpha testing keeps them.

On the merged mesh, `occlusion` reads what was baked, AO outside and the sky's share inside, for views of it alone or shading of your own, and `aoIntensity` scales how much AO the outside's materials apply.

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
