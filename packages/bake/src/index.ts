import { rebatch, type BakeInput, type BakedMap, type BatchData } from "@drawcall/merge";
import { BackSide, DoubleSide } from "three/webgpu";
import type { Baking } from "./options.ts";
import { blurred, mapOf, texelsOf } from "./texels.ts";
import { occluders } from "./trace/occluders.ts";
import { TRACED, Tracer } from "./trace/tracer.ts";
import { unwrap } from "./unwrap.ts";
import { vertexValues } from "./vertices.ts";

// Distances in metres, which a bake turns into scene units by its unit.
/** How far off its surface a point traces, so as not to meet its own surface. */
const OFFSET = 0.0005;
/** How near a lamp a surface gathering its light counts it: few rays meet a surface right by one, such as its shade. */
const NEAR = 0.25;
/** How far across a lamp is, which softens its shadows. */
const LAMP = 0.05;
/** How long an inside's occluders are at most, each gathering light once, at its centre. */
const GATHERED = 0.5;
/** How far bounced light is blurred across, which varies slowly and its rays leave noisy. */
const BOUNCE_BLUR = 0.12;
/**
 * How far AO is blurred across, and direct light inside, the sky's through the openings and the lamps': the rays of
 * neighbouring texels point different ways, and the blur evens out their noise.
 */
const DIRECT_BLUR = 0.04;

/**
 * Texels of the map's density that the median triangle of a mesh, a connected part of a batch, spans at most to take
 * its values at its vertices rather than from texels of its own, as finely tessellated scans do: texels inside so small
 * triangles would add little their corners miss, while their charts, padded at every level, would cost several times
 * their texels.
 */
const SMALL = 4;
/** Rays per point inside, where few leave through the openings. */
const INSIDE_RAYS = 512;
/** Bounces of light inside: of the sky's light, through the openings, and of the lamps', beyond which a series adds the rest. */
const BOUNCES = 2;

/**
 * Bake over the opaque table batches of a merged mesh on `device`, as `baking` says:
 *
 * - Outside, AO: the share of the cosine-weighted hemisphere no occluder blocks within the radius.
 * - Inside, light: the sky light reaching a point through the openings under a unit sky, directly or off the surfaces,
 *   and with lamps their irradiance, direct with soft shadows and bounced, both gathered at every occluder twice
 *   over. Direct and bounced light are each blurred within each chart.
 *
 * Each receiving batch splits in two: the meshes of small triangles, such as scans, which take their values at their
 * vertices, and the rest, which are unwrapped into charts of the baked map, every texel bilinear filtering reads traced,
 * then blurred and filled. Double-sided batches bake each side, which the side drawn takes. Every opaque
 * batch occludes, an alpha-tested one by the share of each triangle `coverage` gives; transparent batches, and batches of
 * materials kept as they are, pass unchanged.
 */
export async function bake(
  { batches, coverage, albedo, lights }: BakeInput,
  device: GPUDevice,
  baking: Baking,
): Promise<{ batches: BatchData[]; baked: BakedMap }> {
  const metres = (length: number) => length / baking.unit;
  const density = baking.density * baking.unit;
  const inside = "inside" in baking;
  const opaque = batches.filter((batch) => !transparent(batch));
  const opaqueCoverage = batches.flatMap((batch, b) => (transparent(batch) ? [] : [coverage[b]]));
  const tracer = new Tracer(
    device,
    occluders(opaque, opaqueCoverage, albedo, inside ? metres(GATHERED) : 2 * metres(baking.outside.radius)),
    // Inside, rays reach as far as it spans, and count as open once they leave it.
    inside ? extentOf(opaque) : metres(baking.outside.radius),
    metres(OFFSET),
    inside && baking.inside.lamps ? lights : [],
    metres(LAMP),
    inside ? INSIDE_RAYS : undefined,
  );
  try {
    if (inside) await tracer.gather(BOUNCES, metres(NEAR));
    // Per receiver, its meshes of small triangles and the rest, back-sided ones turned to face the way they show.
    const receivers = opaque.filter((batch) => batch.materialId);
    const parts = receivers.map((batch) => splitDense(turnedBack(batch), SMALL / density));
    const dense = parts.flatMap(({ dense }) => (dense ? [dense] : []));
    const charted = parts.flatMap(({ charted }) => (charted ? [charted] : []));
    // What is stored of what reaches a point, direct and bounced: AO, or sky light then lamplight, red, green and blue.
    const stored = inside ? [3, 0, 1, 2] : [3];
    const values = await vertexValues(dense, dense.map(twoSided), stored.length, async (points) => {
      const traced = await tracer.trace(points);
      return Float32Array.from({ length: (traced.length / TRACED) * stored.length }, (_, j) => {
        const [i, k] = [Math.floor(j / stored.length), stored[j % stored.length]];
        return traced[TRACED * i + k] + traced[TRACED * i + 4 + k];
      });
    });
    const valued = dense.map((batch, b) => ({ ...batch, baked: values[b].front, bakedBack: values[b].back }));
    // Light is seen up close, inside, without mip levels.
    const unwrapped = await unwrap(charted, charted.map(twoSided), density, !inside);
    if (unwrapped.density < density)
      console.warn(
        `@drawcall/mesh: the baked map holds ${(unwrapped.density / baking.unit).toPrecision(3)} texels per metre rather than the ${baking.density} asked, to fit its largest size; shadows on large surfaces are softer`,
      );
    let map: BakedMap["map"] = null;
    if (unwrapped.width) {
      const texels = texelsOf(unwrapped.batches, unwrapped.width, unwrapped.height);
      const traced = await tracer.trace(texels.points);
      const count = traced.length / TRACED;
      // A channel of what was traced, unknown inside a solid.
      const channel = (k: number) => Float32Array.from({ length: count }, (_, i) => (Number.isNaN(traced[TRACED * i + 3]) ? NaN : traced[TRACED * i + k]));
      const blur = (k: number, across: number) => blurred(texels, channel(k), Math.max(1, Math.round(metres(across) * unwrapped.density)));
      // Inside, direct light kept sharper than what bounces in.
      const light = (k: number) => {
        const [direct, bounced] = [blur(k, DIRECT_BLUR), blur(k + 4, BOUNCE_BLUR)];
        return direct.map((value, i) => value + bounced[i]);
      };
      map = { width: unwrapped.width, height: unwrapped.height, texels: mapOf(texels, inside ? stored.map(light) : [blur(3, DIRECT_BLUR)]) };
    }
    // Each receiver as its parts, turned back.
    let [d, c] = [0, 0];
    const baked = new Map(
      receivers.map((batch, i) => {
        const { dense, charted } = parts[i];
        return [batch, [charted && unwrapped.batches[c++].batch, dense && valued[d++]].flatMap((part) => (part ? [turnedBack(part)] : []))];
      }),
    );
    return { batches: batches.flatMap((batch) => baked.get(batch) ?? [batch]), baked: { kind: inside ? "light" : "ao", map } };
  } finally {
    tracer.destroy();
  }
}

/**
 * `batch` as its meshes, parts of it whose triangles share vertices, whose median triangle's longest side is at most
 * `small`, which take their values at their vertices, and the rest, either null for none.
 */
function splitDense(batch: BatchData, small: number): { dense: BatchData | null; charted: BatchData | null } {
  const { index, position: p } = batch;
  const root = Uint32Array.from({ length: p.length / 3 }, (_, v) => v);
  const find = (v: number): number => {
    while (root[v] !== v) v = root[v] = root[root[v]];
    return v;
  };
  for (let i = 0; i < index.length; i += 3) for (const q of [1, 2]) root[find(index[i + q])] = find(index[i]);
  const length = (u: number, w: number) => Math.hypot(p[3 * w] - p[3 * u], p[3 * w + 1] - p[3 * u + 1], p[3 * w + 2] - p[3 * u + 2]);
  const meshes = new Map<number, number[]>();
  for (let t = 0; t < index.length; t += 3) {
    const [a, b, c] = [index[t], index[t + 1], index[t + 2]];
    const longest = Math.max(length(a, b), length(b, c), length(c, a));
    meshes.get(find(a))?.push(longest) ?? meshes.set(find(a), [longest]);
  }
  const isDense = new Map([...meshes].map(([mesh, lengths]) => [mesh, lengths.sort((x, y) => x - y)[lengths.length >> 1] <= small]));
  const part = (dense: boolean): BatchData | null => {
    const from: number[] = [];
    const made = new Map<number, number>();
    const kept: number[] = [];
    for (let i = 0; i < index.length; i++) {
      if (isDense.get(find(index[i - (i % 3)])) !== dense) continue;
      let v = made.get(index[i]);
      if (v === undefined) made.set(index[i], (v = from.push(index[i]) - 1));
      kept.push(v);
    }
    return kept.length ? rebatch(batch, Uint32Array.from(kept), from) : null;
  };
  return { dense: part(true), charted: part(false) };
}

/** How far the opaque `batches` span: the diagonal of their bounds. */
function extentOf(batches: BatchData[]): number {
  const [low, high] = [
    [Infinity, Infinity, Infinity],
    [-Infinity, -Infinity, -Infinity],
  ];
  for (const { position } of batches)
    for (let i = 0; i < position.length; i++) [low[i % 3], high[i % 3]] = [Math.min(low[i % 3], position[i]), Math.max(high[i % 3], position[i])];
  return Math.hypot(high[0] - low[0], high[1] - low[1], high[2] - low[2]);
}

/** The side a table batch draws, or none for a batch of a material kept as it is. */
const sideOf = ({ material }: BatchData) => ("state" in material ? material.state.side : undefined);

const twoSided = (batch: BatchData) => sideOf(batch) === DoubleSide;

/** `batch` turned around if it draws its back faces alone, which it shows: its triangles wound the other way and its normals reversed. */
function turnedBack(batch: BatchData): BatchData {
  if (sideOf(batch) !== BackSide) return batch;
  const index = batch.index.slice();
  for (let t = 0; t < index.length; t += 3) [index[t + 1], index[t + 2]] = [index[t + 2], index[t + 1]];
  return { ...batch, index, normal: batch.normal.map((n) => -n) };
}

function transparent({ material }: BatchData): boolean {
  return "state" in material ? material.state.transparent === true : material.kept.transparent === true;
}
