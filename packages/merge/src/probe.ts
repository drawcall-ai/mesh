import { Box3, Object3D } from "three/webgpu";

/**
 * A reflection probe in a merge's source: a room's own environment, baked into a cubemap captured from the probe's
 * position, as the merged mesh stands lit by its baked light. Surfaces of the merged mesh inside its `box` reflect it,
 * projected onto the box so that reflections line up with the room's walls, rather than the scene's environment, which
 * lights the surfaces in no probe's box. It stands at the box's centre until moved: capture a room at eye height, away
 * from its lamps, whose light up close would show in every reflection of it.
 */
export class ReflectionProbe extends Object3D {
  readonly isReflectionProbe = true;
  override type = "ReflectionProbe";

  /** `box`, in the space of the probe's parent, holds the surfaces it lights, such as a room's walls, floor and ceiling. */
  constructor(readonly box: Box3 = new Box3()) {
    super();
    if (!box.isEmpty()) box.getCenter(this.position);
  }

  override copy(source: this, recursive?: boolean): this {
    super.copy(source, recursive);
    this.box.copy(source.box);
    return this;
  }
}
