---
name: mesh
description: Merge a static three.js WebGPU scene, of primitives and glTF models with PBR materials, into a few draw calls with @drawcall/mesh's CachedMeshLoader, baking at build time its lamps, glowing surfaces, ambient occlusion and room reflection probes, cached with @drawcall/cache. Use when a static three.js scene draws too many calls or should look lit like a game engine's baked scenery; not for animated, skinned, or individually moved, culled or picked objects.
---

# @drawcall/mesh

`CachedMeshLoader` turns a static scene into a `MergedMesh`, a group with one mesh per draw: every standard material becomes a row of a material table that one draw reads per vertex, so a room of dozens of textured materials draws in one call. It also bakes, once, what the source holds: its point and spot lights into a light map, its reflection probes, `ReflectionProbe` from `@drawcall/mesh`, into cubemaps and, where asked, AO and what glows. Nothing about it changes at runtime: keep what moves, hides, or is culled or picked one by one as ordinary meshes beside it, and split a large world, such as a town, into a load per area, since three culls each draw as a whole. It draws with `WebGPURenderer` on WebGPU only.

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

Add the `cache()` plugin from `@drawcall/cache/vite` to the app's Vite config: it merges and bakes each load in Node during development and builds, which needs the optional peer dependencies `@drawcall/webgpu` and `sharp` installed, and pages read the result without running `source`. Write each load literally, with `source` inline and importing what it uses dynamically, as the cache skill at `node_modules/@drawcall/cache/skills/cache/SKILL.md` explains; editing the source's modules or the `bake` option bakes again. Deploy the warmed `_cache` directory with the page. A missing output fails the load in browsers. Each load stores one `merged.glb` there, which viewers that support `KHR_meshopt_compression`, such as three.js's, open to show the merge's draws and materials, though not what it baked.

When sharing an immutable cache, bake each scene on one machine and let the others download the result. Different GPUs can produce slightly different lighting values and therefore different bytes for the same key.

## Build the source

Return the scene with its textures loaded: await the loaders, since the merge reads every texture once. In Node the source runs with the browser globals three's loaders need, but relative URLs resolve against no page; load public files by their paths below `public/`, such as `/models/tree.gltf`, through a `LoadingManager` inside the source so edits invalidate the merged mesh, whose URL modifier is `resolvePublicURL` from `@drawcall/cache`:

```ts
const manager = new LoadingManager();
manager.setURLModifier(resolvePublicURL);
const tree = await new GLTFLoader(manager).loadAsync("/models/tree.gltf");
```

glTF models load with `GLTFLoader` as they are, meshopt-compressed ones included. World transforms and draw ranges are baked in, instanced meshes give a copy per instance, and hidden objects are left out. Point and spot lights, `ReflectionProbe`s and `SkyPortal`s bake and leave the merged mesh. Anything else but static meshes, such as lines, LODs, skinned meshes, directional, hemisphere or ambient lights, or cameras, is refused with an error that names it: add the sun, the sky's lights and cameras beside the merged mesh. Faces of different materials in one plane z-fight once merged into one draw: separate them, such as by a millimetre.

What a material is decides its draw:

- `MeshStandardMaterial`, a `MeshStandardNodeMaterial` without nodes of its own, or a `MeshPhysicalMaterial` whose only physical features are its index of refraction and specular, as glTF exporters give, goes into the table with its factors and its `map`, `normalMap` (tangent space), `emissiveMap`, `aoMap`, `roughnessMap` and `metalnessMap`, each with its own uv transform and sampler, except that the last three pack into one texture and must share them. Anything else on it, such as other maps, a second uv set, `envMapIntensity` other than 1, or nodes, is refused with an error that names it.
- Table materials that agree on pipeline state (side, transparency, blending, depth, alpha testing) and on which maps they have share a draw. Each distinct state costs a draw, two in a load with reflection probes where some of its triangles take a probe and some none: prefer opaque single-sided materials, and alpha testing only where needed. Shadow flags never split a draw. Transparent table materials of one state blend in one draw in source order, unsorted, so keep transparent objects that overlap as ordinary meshes beside the merged mesh.
- Any other material without textures, such as a transmissive `MeshPhysicalMaterial` for glass, draws as it is in a draw of its own. Other textured materials, and node and shader materials, are refused.

Textures are stretched to the smallest power-of-two square that holds them, so a 2048×1024 map stores as 2048². Without resource tables (see Draw it), each combination of size, colour space, mip levels and sampler takes one of the few texture arrays a shader samples: keep a scene's textures to a few sizes and samplers, or the first draw fails naming the texture.

## Choose what to bake

The sky is not baked in but multiplied in, so the merged mesh follows whatever sky the scene it is added to has, at any hour:

- **AO**: `bake: { ao: true }` bakes the share of the sky's light that reaches each surface, directly or bounced, about 1 in the open and a few percent in a room, and the way it comes from. It multiplies the scene's environment and its ambient and hemisphere lights, and the environment lights each surface from the way its light comes, the sky a window shows rather than the sky overhead. So rooms lit through their windows follow the scene's sky, its hour, tint or HDRI, with nothing switched at runtime. For a scene standing on the ground, such as a building, give `bake.ground` the ground's reflectance: the sky below the horizon is then blocked and the ground's bounce comes in instead, however far the model's own ground reaches. Leave it unset for scenes with sky all round, such as a ship in space.
- **Light map**: point and spot lights bake, direct with soft shadows as wide as a light's `userData.size`, and bounced. The light adds to the scene's own lighting, whatever the sky. With `bake: { emissive: true }`, opaque table materials' emission also lights the rest as area lights, so screens and light strips light what faces them without lamps of their own. Leave it off where a lamp already gives what glows its light, as a bulb does its shade, or that light counts twice; without it, emissive surfaces glow but light nothing.
- **Reflection probes**: add a `ReflectionProbe` per room, with a `Box3` holding the room's surfaces, both in the space of the probe's parent. It stands at the box's centre: set its position to eye height away from the room's lamps, whose light up close would show in every reflection. Triangles whose centre lies in its box, or just around it facing back into it, such as a window frame's inner side, reflect its baked cubemaps, box-projected, in place of the scene's environment; a wall's outer face and what stands out from it do not. A large triangle running through two rooms, such as one floor under both, reflects one of them throughout: split such faces at the walls. A probe sees a uniform sky through the windows, not the scene's.
- **Sky portals**: with `ao: true`, add a `SkyPortal` from `@drawcall/mesh` over each window and door the rooms' daylight comes in by, covering the whole opening, glass included, such as in the wall's outer face. Portals remove the noise of rooms lit only through their openings, but only steer the rays: an opening without one still lets the sky in, just noisily, and one over a wall lets nothing in. Open scenes, where most rays find the sky anyway, need none.

Glass and other transparent or kept materials neither occlude nor receive in the bake; the sun's shadow map is three's, so turn off `castShadow` on glass for the sun to shine through it. On the merged mesh, `occlusion` and `irradiance` are nodes of the baked AO and light, for views of them alone or shading of your own.

For a building, merge its outside and its rooms, with their lamps and probes, in one load with `ao: true`: one bake lights it all, so the walls shadow the lamps, a lamp lights the next room through its door and the garden through its window, and every room's probe sees the house as it stands. A directional light, such as the sun, is not baked: it lights the merged mesh with its shadow map, without bouncing, and its shadows need each room closed, such as walls of a single face with `shadowSide: DoubleSide`.

Light the scene with one sky, set as the environment and drawn as the background, so that what lights a surface through its AO is what it reflects; a studio environment such as `RoomEnvironment` outdoors, or a hemisphere light on top of an environment, lights it twice. Give the sky, the lamps and what glows one scale, as real light has: if the sky's irradiance `S`, the light it gives open ground, π times its mean radiance over the upper hemisphere, stands for about 10 000 lux, a lamp of `C` candela takes an intensity of `C × S / 10 000`, a 60 W bulb under a sky of 1 about 0.006, and a surface glowing at `L` cd/m² an emissive intensity of `L × S / 10 000`. A room lit so is far darker than the garden outside, as a real one is, its daylight a few percent of the sky's: expose the view for where the camera is, tens of times brighter indoors, such as through `renderer.toneMappingExposure`, rather than brightening the lamps.

Give a scene in centimetres or inches its `unit`. A higher `density` sharpens lamp shadows and contact shadows at more memory and bake time; a small scene, such as a tabletop, needs a higher one for its shadows to show at all. Over every baked surface of a load, the light map takes 4 bytes a texel once anything in it sheds light, and AO about 4, so a large outside with one lamp pays for a whole light map, and a vast surface, such as a field, is better in a load of its own at a lower `density`.

## Shade merged materials

A table holds factors and textures, not nodes, so procedural shading is added after merging. Keep its parameters in the source material's `userData`, which must be JSON, and remove the nodes. The merged mesh lists each table material's `name` and `userData` by material ID, and the `materialId` node gives that ID per vertex. A node added to a merged material runs for every fragment of every material it draws, so gate an expensive one with `If` on its material's parameter:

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
  If(strength.greaterThan(0), () => {
    tint.assign(weathering(strength)); // your own shading
  });
  return vec4(tint, 1);
})();
merged.traverse((node) => {
  if (node instanceof Mesh && node.material instanceof MergedMaterial) node.material.colorNode = node.material.colorNode.mul(grime);
});
```

Each draw keeps its positions relative to its own centre: shade by `positionWorld`, as `positionGeometry` matches neither the source nor the world.

## Draw it

The merged materials register their textures with the renderer that first draws them, which must be the only renderer drawing them and the only renderer of its device. Create it on a device from `bindlessDevice()`, which samples any number of textures through WebGPU resource tables where the browser has them, behind Chrome's unsafe-WebGPU flag, and through texture arrays elsewhere:

```ts
import { bindlessDevice } from "@drawcall/mesh";

const renderer = new WebGPURenderer({ device: await bindlessDevice() });
await renderer.init();
```

`bindless(renderer).byteLength` reports the texture memory they hold. On a device with resource tables, three's `BundleGroup` cannot draw. Dispose a merged mesh before its renderer; its clones share what it frees.

## Draw copies

A static scene repeated, such as a street of one house, loads once. `clone()` gives a copy that draws the same geometries, materials, textures and baked maps at its own place, a draw per batch of each copy. To draw every copy in the same few draws, instance it: each copy's AO, light and reflection probes follow its own placement, turned or moved, whether three's `InstancedMesh` draws a batch's geometry and material or a level of detail does. With @drawcall/lod, make the merged mesh's load the inline source of a `CachedLodLoader` load, each call of which gives a fresh merged mesh, as lod needs of an inline source. lod draws the merged mesh for the nearest copies and its levels, baked from it, for the rest:

```ts
import { CachedLodLoader, Lod } from "@drawcall/lod";
import { CachedMeshLoader } from "@drawcall/mesh";

const levels = await new CachedLodLoader().loadAsync({
  source: () => new CachedMeshLoader().loadAsync({ source: async () => (await import("./house.ts")).house(), bake: { ao: true } }),
  levels: [
    { type: "baked", maxPixels: 320 },
    { type: "empty", maxPixels: 3 },
  ],
});
const street = new Lod(levels, 50);
```

## Hand the merged mesh on

What a merged mesh baked, its lamps' light and AO, is in its materials and geometry, so wherever three draws it with its own materials, such as in another library's bake, its surfaces show that light on top of that scene's own; give such a consumer a merged mesh, not the source, where it should see the lamps.

A consumer with its own renderer (see Draw it), or another cached load's inline function, which cannot take the merged mesh the page holds, needs its own load of it: inside an inline function, load the scene again, as the cache skill's nested loads show. Written in the same module with its `loadAsync` arguments as the same text, indentation included, it keys the same entry and the scene bakes once. Arguments on one line, such as `{ source: async () => (await import("./house.ts")).house(), bake: { ao: true } }`, stay the same text at any indentation, unless a formatter wraps them.
