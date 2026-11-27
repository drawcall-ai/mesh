// The Node.js entry, which the `node` export condition selects: the browser entry's exports, with the CachedMeshLoader
// that builds in Node, as the cache plugin runs it.
import { CachedMeshLoader as BrowserCachedMeshLoader } from "./loader.ts";
import { node } from "./platform/node.ts";

export * from "./index.ts";

/** CachedMeshLoader in Node, which builds on @drawcall/webgpu and stores textures with sharp. */
export class CachedMeshLoader extends BrowserCachedMeshLoader {
  protected override readonly platform = node;
}
