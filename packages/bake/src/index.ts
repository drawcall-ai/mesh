import { type BakeInput, type BakedMap, type BatchData } from "@drawcall/merge";
import { BackSide, DoubleSide } from "three/webgpu";
import type { Baking } from "./options.ts";
import { blurred, mapOf, texelsOf } from "./texels.ts";
import { occluders } from "./trace/occluders.ts";
import { AT, TRACED, Tracer } from "./trace/tracer.ts";
import { unwrap } from "./unwrap.ts";
import { vertexValues } from "./vertices.ts";

// Distances in metres, which a bake turns into scene units by its unit.
/** How far off its surface a point traces, so as not to meet its own surface. */
const OFFSET = 0.0005;
/** How near a lamp a surface gathering its light counts it: few rays meet a surface right by one, such as its shade. */
const NEAR = 0.25;
/** How far across a lamp is that gives no size of its own, which softens its shadows. */
const LAMP = 0.05;
/** How long the occluders are at most, each gathering light once, at its centre. */
const GATHERED = 0.5;
/** How far bounced light is blurred across, which varies slowly and its rays leave noisy. */
const BOUNCE_BLUR = 0.3;
/**
 * How far the lamps' direct light and AO's contact shadows are blurred across: the rays of neighbouring texels point
 * different ways, and the blur evens out their noise.
 */
const DIRECT_BLUR = 0.04;
/**
 * How far the sky's light from beyond the contact distance is blurred across, which varies slowly, the openings
 * shedding it as large as they are, and few of whose rays find the openings in a dim room.
 */
const SKY_BLUR = 0.3;
/** How near occluders cast AO's contact shadows, kept sharp while the sky's light from farther is blurred. */
const CONTACT = 0.5;

/**
 * Texels of the map's density that the median triangle of a mesh, a connected part of a batch, spans at most to take
 * its values at its vertices rather than from texels of its own, as finely tessellated scans do: texels inside so small
 * triangles would add little their corners miss, while their charts, padded at every level, would cost several times
 * their texels.
 */
const SMALL = 4;
/** Rays per point of a lit bake or AO of unbounded reach, where few may leave through a room's openings. */
const FAR_RAYS = 512;
/** Bounces of light: of the sky's and of the lamps', beyond which a series adds the rest. */
const BOUNCES = 2;

/**
 * Bake over the opaque table batches of a merged mesh on `device`, as `baking` says, or nothing, as null, where it
 * asks for no AO and the source has no lights:
 *
 * - Light, where the source has lights: the irradiance of its point and spot lights, direct with soft shadows, and
 *   bounced, gathered at every occluder twice over and a series for the bounces beyond. Direct and bounced light are
 *   each blurred within each chart.
 * - AO, where asked: the share of a uniform sky's irradiance that reaches a point, directly or bounced off the
 *   surfaces as the lamps' light is, which three's AO multiplies the scene's environment and ambient light by, so that
 *   it follows whatever sky the scene has. Occluders beyond the radius, if any, count as the scene's environment. Its
 *   contact shadows are kept sharp, while the sky's light from farther, which few rays find in a dim room, is blurred.
 *
 * The meshes of small triangles, such as scans, take their values at their vertices, as `baked`, and the rest are
 * unwrapped into charts of the baked map, every texel bilinear filtering reads traced, then blurred and filled.
 * Double-sided batches bake each side, which the side drawn takes. Every opaque batch occludes, an alpha-tested one by
 * the share of each triangle `coverage` gives; transparent batches, and batches of materials kept as they are, pass
 * unchanged.
 */
export async function bake(
  { batches, coverage, albedo, lights }: BakeInput,
  device: GPUDevice,
  baking: Baking,
): Promise<{ batches: BatchData[]; baked: BakedMap } | null> {
  const lit = lights.length > 0;
  const { ao } = baking;
  if (!lit && !ao) return null;
  const metres = (length: number) => length / baking.unit;
  const density = baking.density * baking.unit;
  const opaque = batches.filter((batch) => !transparent(batch));
  const opaqueCoverage = batches.flatMap((batch, b) => (transparent(batch) ? [] : [coverage[b]]));
  // Lit or unbounded, rays reach as far as the mesh spans, and leave it beyond.
  const extent = extentOf(opaque);
  const radius = ao?.radius ? metres(ao.radius) : extent;
  const reach = lit ? extent : radius;
  const tracer = new Tracer(
    device,
    occluders(opaque, opaqueCoverage, albedo, metres(GATHERED)),
    reach,
    radius,
    Math.min(radius, metres(CONTACT)),
    metres(OFFSET),
    lights,
    metres(LAMP),
    lit || !ao?.radius ? FAR_RAYS : undefined,
  );
  try {
    await tracer.gather(BOUNCES, metres(NEAR));
    // The receivers turned to face the way they show, if back-sided, and per triangle whether it takes values at its vertices.
    const receivers = opaque.filter((batch) => batch.materialId).map(turnedBack);
    const dense = receivers.map((batch) => denseTriangles(batch, SMALL / density));
    // What is stored of what reaches a point: light, red, green and blue, then AO, of those baked.
    const stored = [...(lit ? [0, 1, 2] : []), ...(ao ? [3] : [])];
    const values = await vertexValues(receivers, dense, receivers.map(twoSided), stored.length, async (points) => {
      const traced = await tracer.trace(points);
      return Float32Array.from({ length: (traced.length / TRACED) * stored.length }, (_, j) => {
        const [i, k] = [Math.floor(j / stored.length), stored[j % stored.length]];
        const at = TRACED * i;
        if (Number.isNaN(traced[at + AT.open])) return NaN;
        return k === 3 ? traced[at + AT.far] + traced[at + AT.near] : traced[at + AT.direct + k] + traced[at + AT.bounced + k];
      });
    });
    const valued = receivers.map((batch, b) => ({ ...batch, baked: values[b].front, bakedBack: values[b].back }));
    // AO is a block-compressed table texture with mip levels; light alone is seen up close, without them.
    const unwrapped = await unwrap(valued, dense, receivers.map(twoSided), density, ao !== null);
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
      const channel = (k: number) =>
        Float32Array.from({ length: count }, (_, i) => (Number.isNaN(traced[TRACED * i + AT.open]) ? NaN : traced[TRACED * i + k]));
      const blur = (k: number, across: number) => blurred(texels, channel(k), Math.max(1, Math.round(metres(across) * unwrapped.density)));
      const value = (k: number) => {
        if (k < 3) {
          // The lamps' direct light kept sharper than the bounced.
          const [direct, bounced] = [blur(AT.direct + k, DIRECT_BLUR), blur(AT.bounced + k, BOUNCE_BLUR)];
          return direct.map((v, i) => v + bounced[i]);
        }
        // The sky's light from beyond the contact distance as its sharp open share times the light its open rays
        // bring each, which varies slowly and is blurred wide, as the ratio of the wide blurs.
        const [open, far, wide, near] = [blur(AT.open, DIRECT_BLUR), blur(AT.far, SKY_BLUR), blur(AT.open, SKY_BLUR), blur(AT.near, SKY_BLUR)];
        return open.map((v, i) => (wide[i] > 0 ? (v * far[i]) / wide[i] : 0) + near[i]);
      };
      map = { width: unwrapped.width, height: unwrapped.height, texels: mapOf(texels, stored.map(value)) };
    }
    const baked = new Map(opaque.filter((batch) => batch.materialId).map((batch, b) => [batch, turnedBack(unwrapped.batches[b].batch)]));
    return { batches: batches.map((batch) => baked.get(batch) ?? batch), baked: { light: lit, ao: ao !== null, map } };
  } finally {
    tracer.destroy();
  }
}

/**
 * Per triangle of `batch`, 1 for those of a mesh, a part of it whose triangles share vertices, whose median triangle's
 * longest side is at most `small`, which take their values at their vertices, else 0.
 */
function denseTriangles({ index, position: p }: BatchData, small: number): Uint8Array {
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
  return Uint8Array.from({ length: index.length / 3 }, (_, t) => (isDense.get(find(index[3 * t])) ? 1 : 0));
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
