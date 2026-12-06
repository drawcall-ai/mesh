import { Group } from "three/webgpu";
import { inside } from "./cabin.ts";
import { outside } from "./hull.ts";

/** The whole starship: its outside, and its inside with its lamps and, to `merge`, its reflection probes. */
export const ship = ({ merge }: { merge: boolean }): Group => new Group().add(outside(), inside({ merge }));
