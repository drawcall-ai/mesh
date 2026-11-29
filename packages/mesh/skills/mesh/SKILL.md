---
name: mesh
description: Merge a static three.js scene (primitives and loaded models with PBR materials and textures) into as few draw calls as possible with @drawcall/mesh's CachedMeshLoader, baking at build time what it holds, as standard engines do: its lamps into a light map, its reflection probes into box-projected cubemaps, and ambient occlusion that the scene's own sky lights it through, for WebGPURenderer, cached with @drawcall/cache. Use when a static scene draws too many calls, holds too much texture memory, or needs baked lighting, AO or room reflections; not for animated, skinned or individually culled and picked objects.
---

# @drawcall/mesh

`CachedMeshLoader` turns a static scene into a `MergedMesh`: a group with one mesh per draw. Every standard material lands in a material table that one draw reads per vertex, so a room, a building or a level of dozens of textured materials draws in one call, and its textures are compressed on the GPU as BC7 or ASTC blocks of a byte per texel. A merged scene loads about as fast as its source, the compression at load buying a third or less of its texture memory, and draws far cheaper. It also bakes, once, at build time, what the source holds: its lights, its reflection probes and, where asked, AO (see Choose what to bake); nothing about it changes at runtime. It suits scenery that never moves. Merged objects cannot move, hide, be culled or be picked one by one, so keep those as ordinary meshes beside the merged mesh; three culls each draw as a whole, so split a large world, such as a town, into a load per area. It draws with `WebGPURenderer` on WebGPU only.

## Write the load

```ts
import { CachedMeshLoader } from "@drawcall/mesh";

const merged = await new CachedMeshLoader().loadAsync({
  source: async () => {
    const { house } = await import("./house.ts");
    return house();
  },
  bake: { ao: true },
});
scene.add(merged);
```

Add the `cache()` plugin from `@drawcall/cache/vite` to the app's Vite config: it merges each load in Node during development and builds, and pages read the result without running `source`. Write one literal load per scene, with `source` inline and importing what it uses dynamically, as the cache skill at `node_modules/@drawcall/cache/skills/cache/SKILL.md` explains; editing the source's modules, or the `bake` option, merges and bakes again. Under a Vite `base`, pass the cache's URL, as in ``new CachedMeshLoader(manager, { basePath: `${import.meta.env.BASE_URL}_cache/` })``. A page that misses merges and bakes the scene itself on its own GPU: for a house in its garden, outside and in, that takes most of a minute on a desktop GPU, the main thread blocked for seconds at a time while the baked maps unwrap and fill, so let the plugin warm loads that bake. `source` gets the loader's `LoadingManager`, which it may load the scene's files through.

## Build the source

Return the scene with its textures loaded: await the loaders, since the merge reads every texture once. In Node the source runs with the browser globals three's loaders need, but relative URLs resolve against no page; load public files through a `LoadingManager` whose URL modifier applies `publicURL` from `@drawcall/cache` to their paths, and passes `blob:` URLs through as they are, which textures embedded in a GLB load from:

```ts
manager.setURLModifier((url) => (url.startsWith("blob:") ? url : publicURL(new URL(url).pathname)));
```

glTF models load with `GLTFLoader` as they are, meshopt-compressed and quantized ones included. World transforms and draw ranges are baked in, and instanced meshes give a copy per instance. Hidden objects and materials are left out, and render order, layers, and a scene's background and environment do not carry over. Point and spot lights and `ReflectionProbe`s bake (see Choose what to bake) and leave the merged mesh. Anything else but plain static meshes, such as lines, LODs, skinned meshes, directional, hemisphere or ambient lights, or cameras, is refused with an error that names it: add the sun, the sky's lights and cameras beside the merged mesh. Faces of different materials that overlap in one plane z-fight once merged into one draw, where their order is no longer fixed: separate them in the model, such as by a millimetre.

What a material is decides its draw:

- `MeshStandardMaterial`, or `MeshStandardNodeMaterial` without nodes of its own, or a `MeshPhysicalMaterial` whose only physical features are its index of refraction and specular intensity and colour, as glTF exporters give, goes into the table with its colour, opacity, roughness, metalness, emission, normal scale and occlusion intensity, and with `map`, `normalMap` (tangent space), `emissiveMap`, `aoMap`, `roughnessMap` and `metalnessMap`. Occlusion, roughness and metalness pack into one texture, so those three maps must share one transform, sampler and whether they have mip levels. Each map keeps its own offset, repeat and rotation, its wrapping, filtering and anisotropy. Anything else on a material, such as other maps, maps on other uv sets, an `envMapIntensity` other than 1, or custom nodes, is refused with an error that names it.
- Table materials that agree on pipeline state, such as side, transparency, blending, depth and alpha testing, and on which maps they have, share one draw, except that normal-mapped meshes with tangent attributes, as some glTF models have, draw apart, keeping their tangents. A draw samples only the maps its materials have, so plain materials, such as an untextured lawn, shade cheaply. Imported models are often double-sided, which costs a draw beside single-sided materials. Shadow flags never split a draw: each material casts and receives as the meshes that used it did. Prefer opaque materials, and keep alpha testing to the materials that need it, since each distinct state costs a draw. Transparent table materials of one state merge into one draw whose triangles blend in source order, without three's sorting of objects back to front, so keep transparent objects that overlap as ordinary meshes beside the merged mesh.
- Any other material without textures, such as a transmissive or coated `MeshPhysicalMaterial` for glass, is kept as it is in a draw of its own. Other materials with textures, and node and shader materials, are refused.

Textures are stretched to the smallest power-of-two square that holds them, never shrunk, so a 2048×1024 map stores as 2048². Without resource tables (see Draw it), each combination of size, colour space, mip levels and sampler needs a texture array of its own, and a shader samples only a few: keep a scene's textures to a few sizes and samplers, or the first draw fails.

## Choose what to bake

Bakes are the standard ones of game engines, made when the scene is merged and stored with it. The sky is not baked in but multiplied in, so the merged mesh looks right in any scene it is added to, at any hour:

- **AO**: `bake: { ao: true }` bakes, per surface, the share of the sky's light that reaches it, directly or bounced off the surfaces by their colour, about 1 in the open and a few percent in a room, and the way that light comes from. It multiplies the scene's environment and its ambient and hemisphere lights, as three's `aoMap` does, and the environment lights each surface from the way its light comes, the sky a window shows rather than the sky overhead. So rooms lit through their windows follow whatever sky the scene has, its hour, tint or HDRI, with nothing switched at runtime, and an outside with its ground in the source takes the environment's sky alone, its own ground bouncing the rest. Ambient and hemisphere lights still light along the normal.
- **Light map**: put the scene's lamps in the source. Its point and spot lights bake their direct light, with soft shadows as wide as a light's `userData.size` (5 cm by default), and bounced off its surfaces by their colour. With `bake: { emissive: true }`, what glows lights the rest too, as area lights: each opaque table material sheds its emission, `emissive` times `emissiveIntensity` times its emissive map's mean, as radiance, direct and bounced, so screens, light strips and lit panels light what faces them without lamps of their own. That light is smoothed over some 30 cm, so a glow casts no crisp shadows: give a light that should a point or spot light, and leave `emissive` off where lamps already give what glows its light, as a bulb does its shade, or it lights twice. The light map adds to indirect diffuse light, whatever the sky. Glass and other transparent materials count as open.
- **Reflection probes**: add a `ReflectionProbe` per room, with a `Box3` holding the room's surfaces, from the plan the source was built from, and move it from the box's centre to eye height away from the room's lamps, whose light up close would show in every reflection. Each bakes into cubemaps of the merged mesh lit by its lamps and by the sky through its AO, its openings showing the sky, prefiltered by roughness. The surfaces in and around a probe's box, such as a window's glass in the wall, reflect the probe in place of the scene's environment, projected onto the box so that reflections line up with its walls, its sky as bright as the scene's light on each surface; their diffuse light is the sky through their AO and the light map, as everywhere. A probe's reflection shows a uniform sky through the windows, not the scene's colours and gradient.

So for a building, give its outside and its rooms `bake: { ao: true }`, the rooms their lamps and a probe each, in a load apart from the outside, since a lamp inside would bake onto the outside's walls too. Split the building by which side a face is seen from, for walls and windows alike: faces seen from inside, the walls' inner faces, the room sides of window and door frames, sills and reveals, and the glass's inner face, go to the inside load; faces seen from outside go to the outside load. Load the whole inside in one load, since doors between rooms are not openings. A scene that moves, or whose light is already in its textures, bakes nothing: give it no lights, probes or AO.

Bake what stays as it is. The sun is not baked: a directional light with a shadow map lights both loads and shines through the windows, but the light of its patches on the floor does not bounce, so a sunlit room is darker than a real one. Its shadows need the rooms closed where the two loads meet: let the inside's walls, floors and ceilings cast shadows, and give outer walls that are a single face `shadowSide: DoubleSide`, or the sun shows through their seams. Emissive surfaces glow but light nothing unless the load bakes `emissive`: otherwise give whatever should shed light a point or spot light. Give the sky, the lamps and what glows one scale, as real light has: if the sky's irradiance `S` stands for about 10 000 lux, a lamp of `C` candela takes `C × S / 10 000`, so a 60 W bulb, about 60 candela, under a sky of 1 takes 0.006, and an emissive surface of `L` cd/m² takes an emissive intensity of `L × S / 10 000`, a lamp shade lit by that bulb about 850 cd/m². By day such lamps barely show beside a room's daylight, as real ones do; they light it after dusk.

Light the scene with one sky, a gradient or HDRI drawn as the background and, prefiltered, set as the environment, so that what lights a surface is what it reflects, outside and, through their AO, in the rooms; a studio environment such as `RoomEnvironment` outdoors, or a hemisphere light on top of an environment, lights it twice and washes it out. Give the sun about three times the sky's irradiance, for a clear day's shadows, short of its real tenfold, which would wash out its patches on the floor of a room exposed for the sky's light through its windows, and a shadow `normalBias` of about two shadow-map texels, or sunlit surfaces shadow themselves in stripes that crawl as the camera moves. Keep the sky blue overhead and pale at the horizon, which keeps shadows cool, and the ground below its horizon the colour of the ground the source ends with, which the eye follows into it and which lights rooms' ceilings through their windows. Set each camera's exposure from the light where it stands: a room gets about 5 % of the sky's light through its windows, so a camera inside needs some ten to twenty times the exposure of one outside, and after dusk the lamps' light, and a camera outside at night that of the lit windows.

For a scene in centimetres or inches, give its `unit`: every distance and density is in metres. `density`, 25 texels a metre by default, sharpens lamp shadows, corners and contact shadows at more map memory, and bake time: the light map takes 8 bytes a texel over every surface of the load, once anything in it sheds light, so a large outside with one lamp, or with a few glowing windows baked `emissive`, pays for a whole map; `resolution`, 128 by default, a power of two up to 256, sharpens every probe's cubemap at more memory and download. All of a mesh's probes share one texture, which its materials bind however many there are. A misspelt or misplaced option fails the load with an error that names it. The source and the bake options key the cache, so changing either bakes again.

Meshes of small triangles, such as scans, take their baked values at their vertices; meshes of larger ones take texels of the map, which grows with their area. A vast surface, such as a field, costs map memory for little: give it a load of its own with a lower `density`. Give an outside scene its ground in the source: a house without one floats. Transparent materials and materials kept as they are neither occlude nor receive; alpha-tested ones occlude where alpha testing keeps them.

On the merged mesh, `occlusion` reads the baked AO and `irradiance` the baked light, for views of them alone or shading of your own.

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
