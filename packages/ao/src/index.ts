import type { BatchData } from "@drawcall/merge";
import { refine } from "./refine.ts";
import { Surface, Welder } from "./surface.ts";
import { occluders } from "./trace/occluders.ts";
import { Tracer } from "./trace/tracer.ts";

export interface AOOptions {
  /**
   * How far occluders darken a surface, in the scene's units: from fully at contact to not at all from this distance.
   * Defaults to 1, for scenes in metres.
   */
  radius?: number;
}

/** `options` with every default filled in, checked: what a bake depends on. */
export function resolveAO({ radius = 1 }: AOOptions): Required<AOOptions> {
  if (!(radius > 0 && Number.isFinite(radius))) throw new Error(`@drawcall/mesh: the AO radius must be a positive distance, got ${radius}`);
  return { radius };
}

/**
 * Bake ambient occlusion per vertex into the opaque table batches of a merged mesh on `device`, with options
 * `resolveAO` gave, refining their triangles where AO varies. Every opaque batch occludes; transparent batches, and
 * batches of materials kept as they are, pass unchanged.
 */
export async function bakeAO(batches: BatchData[], device: GPUDevice, { radius }: Required<AOOptions>): Promise<BatchData[]> {
  const opaque = batches.filter((batch) => !transparent(batch));
  const tracer = new Tracer(device, occluders(opaque, 2 * radius), radius);
  try {
    const welder = new Welder();
    const surfaces = opaque.filter((batch) => batch.materialId).map((batch) => new Surface(batch, welder));
    await refine(surfaces, tracer, radius);
    const built = new Map(surfaces.map((surface) => [surface.batch, surface.build()]));
    return batches.map((batch) => built.get(batch) ?? batch);
  } finally {
    tracer.destroy();
  }
}

function transparent({ material }: BatchData): boolean {
  return "state" in material ? material.state.transparent === true : material.kept.transparent === true;
}
