import { Object3D } from "three/webgpu";

/**
 * An opening the sky's light comes in by, such as a window or a door left open: a rectangle `width` by `height` in the
 * portal's own xy plane, centred on it, which its scale stretches. A bake with AO samples the sky through the source's
 * portals as it samples a lamp, aiming a share of each point's rays at them rather than waiting for random rays to find
 * them, so that a room lit only through its windows bakes without their noise. What lies beyond still counts, the
 * ground, trees, an overhang, as does the sky through an opening without a portal.
 */
export class SkyPortal extends Object3D {
  readonly isSkyPortal = true;
  override type = "SkyPortal";

  constructor(
    public width = 1,
    public height = 1,
  ) {
    super();
  }

  override copy(source: this, recursive?: boolean): this {
    super.copy(source, recursive);
    this.width = source.width;
    this.height = source.height;
    return this;
  }
}
