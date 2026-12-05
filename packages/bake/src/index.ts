import { channelsOf, UNBAKED, type BakeInput, type BakeOutput, type BatchData, type LightData } from "@drawcall/merge";
import { BackSide, DoubleSide } from "three/webgpu";
import { partBakingOf, type Baking, type PartBaking } from "./options.ts";
import { smoothed } from "./spatial.ts";
import { blurred, mapOf, texelsOf } from "./texels.ts";
import { occluders } from "./trace/occluders.ts";
import { AT, TRACED, Tracer } from "./trace/tracer.ts";
import { unwrap } from "./unwrap.ts";
import { vertexValues } from "./vertices.ts";

/** How far off its surface a point traces, in metres, so as not to meet its own surface. */
const OFFSET = 0.0005;
/**
 * Texels across the scene, its bounds' diagonal, that its bake's lengths below take at least: they are in texels of the
 * map's density, or of this finer one for a scene too small for its map to resolve them, such as a tabletop.
 */
const ACROSS = 400;
/** Texels across a lamp that gives no size of its own, which softens its shadows. */
const LAMP = 1;
/**
 * Texels along the occluders at most, each gathering light once, at its centre; a lamp counts from half as far to the
 * occluders gathering its light, as few rays meet a surface right by one, such as its shade.
 */
const GATHERED = 12;
/**
 * Texels across which light that varies slowly is smoothed in space, across charts, along surfaces and across them: the
 * light bounced, and the sky's from beyond the contact distance, the openings shedding it as large as they are, whose
 * rays few find in a dim room.
 */
const SMOOTH = [8, 2];
/** Texels within which occluders cast AO's contact shadows, kept sharp while the sky's light from farther is smoothed. */
const CONTACT = 12;
/**
 * Texels across which the direct light, of lamps and what glows, and AO's contact shadows are blurred, within each
 * chart: the rays of neighbouring texels point different ways, and the blur evens out their noise.
 */
const BLUR = 1;
/**
 * Texels of the map's density that the median triangle of a mesh, a connected part of a batch, spans at most to take
 * its values at its vertices rather than from texels of its own, as finely tessellated scans do: texels inside so small
 * triangles would add little their corners miss, while their charts, padded at every level, would cost several times
 * their texels.
 */
const SMALL = 4;
/** Rays per point, of which few may leave through a room's openings. */
const RAYS = 512;
/** Rays per occluder gathering light, which every ray meeting it averages again. */
const GATHER_RAYS = 128;
/** Bounces of light, of the sky's and of the lamps'. */
const BOUNCES = 3;

/**
 * Bake over the opaque table batches of a merged mesh's parts on `device`, as `baking`, the load's options, says, once
 * over them all, every part shadowing and bouncing the light of the others. Each part holds the `ao`, `light` and
 * `density` its own `bake` sets over the load's. Gives null where no part holds AO, nor light that something sheds.
 *
 * - Light, where the source has lights or, where asked, opaque surfaces that glow: the irradiance of its point and
 *   spot lights, direct with soft shadows, and of what glows, as area lights, the rays that meet it, both bounced
 *   BOUNCES times, gathered at every occluder, and a series for the bounces beyond.
 * - AO, where asked: the share of a uniform sky's irradiance that reaches a point, directly or bounced off the
 *   surfaces as the lamps' light is, which three's AO multiplies the scene's environment and ambient light by, so that
 *   it follows whatever sky the scene has; and the mean of the directions that light leaves the scene by, its bent
 *   direction, along which the scene's environment lights the point. Its contact shadows are kept sharp, while the
 *   sky's light from farther, which few rays find in a dim room, is smoothed.
 *
 * The meshes of small triangles, such as scans, take their values at their vertices, as `baked`, and the rest are
 * unwrapped into charts of a baked map, one per group of parts of one `PartBaking`, every texel bilinear filtering
 * reads traced, then smoothed and filled. Double-sided batches bake each side, which the side drawn takes. Every opaque batch
 * occludes, an alpha-tested one by the share of each triangle `coverage` gives; transparent batches, and batches of
 * materials kept as they are, pass unchanged.
 */
export async function bake({ parts, albedo, emission, lights }: BakeInput, device: GPUDevice, baking: Baking): Promise<BakeOutput | null> {
  const bakings = parts.map(({ name, bake }) => partBakingOf(baking, `${name}'s userData.bake`, bake));
  const opaque = parts.flatMap(({ batches }) => batches.filter((batch) => !transparent(batch)));
  const opaqueCoverage = parts.flatMap(({ batches, coverage }) => batches.flatMap((batch, b) => (transparent(batch) ? [] : [coverage[b]])));
  const glowing = baking.emissive && opaque.some(({ materialId }) => materialId?.some((id) => emission[id].some((v) => v > 0)));
  const lit = lights.length > 0 || glowing;
  // The parts by what they hold, light only where something sheds it, each group baked into one map.
  const groups = new Map<string, { baking: PartBaking; parts: number[] }>();
  bakings.forEach(({ light, ao, density }, p) => {
    const holds: PartBaking = { light: lit && light, ao, density };
    if (!holds.light && !holds.ao) return;
    const key = JSON.stringify(holds);
    const group = groups.get(key);
    if (group) group.parts.push(p);
    else groups.set(key, { baking: holds, parts: [p] });
  });
  if (!groups.size) return null;
  // Lamps and what glows light nothing held where no part holds light.
  const lightHeld = [...groups.values()].some((group) => group.baking.light);
  const lamps = lightHeld ? lights : [];
  const perUnit = baking.density * baking.unit;
  const extent = extentOf(opaque);
  /** A length of `texels` of `density` texels per unit in the scene's units (see ACROSS). */
  const span = (texels: number, density = perUnit) => texels / Math.max(density, ACROSS / extent);
  const glow = glowing && lightHeld ? emission : emission.map((): [number, number, number] => [0, 0, 0]);
  const tracer = new Tracer(device, occluders(opaque, opaqueCoverage, albedo, glow, span(GATHERED)), {
    reach: extent,
    contact: span(CONTACT),
    offset: OFFSET / baking.unit,
    lights: lamps,
    lamp: span(LAMP),
    rays: RAYS,
  });
  try {
    await unenclosed(tracer, lamps);
    await tracer.gather(BOUNCES, span(GATHERED / 2), GATHER_RAYS);
    const output: BakeOutput = { parts: parts.map(({ batches }) => ({ batches, baked: UNBAKED })), maps: [] };
    for (const group of groups.values()) {
      const { light, ao } = group.baking;
      const { batches, map } = await bakeGroup(
        tracer,
        group.parts.flatMap((p) => parts[p].batches),
        group.baking,
        baking.unit,
        span,
      );
      if (map) output.maps.push({ light, ao, ...map });
      const baked = { light, ao, maps: map ? output.maps.length - 1 : null };
      for (const p of group.parts) output.parts[p] = { batches: batches.filter((batch) => batch.part === p), baked };
    }
    return output;
  } finally {
    tracer.destroy();
  }
}

/**
 * Bake with `tracer` the `light` and `ao` of a group of parts into the opaque table batches of `batches`, its parts',
 * and one map of `density` texels per metre, in a scene of `unit` metres per unit; `spanOf` turns texels of a density
 * into the scene's units. Gives the batches baked over, and the map, or null where every batch takes its values at its
 * vertices.
 */
async function bakeGroup(
  tracer: Tracer,
  batches: BatchData[],
  { light, ao, density: perMetre }: PartBaking,
  unit: number,
  spanOf: (texels: number, density: number) => number,
): Promise<{ batches: BatchData[]; map: { width: number; height: number; texels: Float32Array } | null }> {
  const density = perMetre * unit;
  const span = (texels: number) => spanOf(texels, density);
  // The receivers, the opaque table batches, turned to face the way they show, if back-sided, and per triangle
  // whether it takes values at its vertices.
  const tabled = batches.filter((batch) => !transparent(batch) && batch.materialId);
  const receivers = tabled.map(turnedBack);
  const dense = receivers.map((batch) => denseTriangles(batch, SMALL / density));
  const channels = channelsOf({ light, ao });
  const values = await vertexValues(receivers, dense, receivers.map(twoSided), channels, async (points) => {
    const traced = await tracer.trace(points);
    const out = new Float32Array((traced.length / TRACED) * channels);
    for (let i = 0; i < traced.length / TRACED; i++) {
      const at = TRACED * i;
      const occlusion = traced[at + AT.far] + traced[at + AT.near];
      const point = [
        ...(light ? [0, 1, 2].map((k) => traced[at + AT.direct + k] + traced[at + AT.bounced + k]) : []),
        ...(ao
          ? [
              occlusion,
              ...bent(
                [0, 1, 2].map((k) => traced[at + AT.leaving + k]),
                occlusion,
              ),
            ]
          : []),
      ];
      out.set(Number.isNaN(traced[at + AT.open]) ? point.map(() => NaN) : point, channels * i);
    }
    return out;
  });
  const valued = receivers.map((batch, b) => ({ ...batch, baked: values[b].front, bakedBack: values[b].back }));
  // AO is mipmapped, as it is seen from afar; light alone is seen up close, without mip levels.
  const unwrapped = await unwrap(valued, dense, receivers.map(twoSided), density, ao);
  if (unwrapped.density < density)
    console.warn(
      `@drawcall/mesh: a baked map holds ${((unwrapped.density / density) * perMetre).toPrecision(3)} texels per metre rather than the ${perMetre} asked, to fit its largest size; shadows on large surfaces are softer`,
    );
  let map: { width: number; height: number; texels: Float32Array } | null = null;
  if (unwrapped.width) {
    const texels = texelsOf(unwrapped.batches, unwrapped.width, unwrapped.height);
    const traced = await tracer.trace(texels.points);
    const count = traced.length / TRACED;
    // A channel of what was traced, unknown inside a solid.
    const channel = (k: number) => Float32Array.from({ length: count }, (_, i) => (Number.isNaN(traced[TRACED * i + AT.open]) ? NaN : traced[TRACED * i + k]));
    const sharp = (k: number) => blurred(texels, channel(k), BLUR);
    // What varies slowly, smoothed in space at once: the lamps' bounced light, and the sky's open share, the light its
    // open rays bring, the light the others bring, and the directions it leaves by.
    const slow = [
      ...(light ? [AT.bounced, AT.bounced + 1, AT.bounced + 2] : []),
      ...(ao ? [AT.open, AT.far, AT.near, AT.leaving, AT.leaving + 1, AT.leaving + 2] : []),
    ];
    const smooth = smoothed(texels.points, slow.map(channel), span(SMOOTH[0]), span(SMOOTH[1]));
    const slowly = (k: number) => smooth[slow.indexOf(k)];
    const stored: Float32Array[] = [];
    if (light)
      for (let k = 0; k < 3; k++) {
        // The direct light, of lamps and what glows, kept sharp.
        const [direct, bounced] = [sharp(AT.direct + k), slowly(AT.bounced + k)];
        stored.push(direct.map((v, i) => v + bounced[i]));
      }
    if (ao) {
      // The sky's light from beyond the contact distance as its sharp open share times the light its open rays bring
      // each, which varies slowly, as the ratio of the smoothed.
      const [open, wide, far, near] = [sharp(AT.open), slowly(AT.open), slowly(AT.far), slowly(AT.near)];
      const leaving = [0, 1, 2].map((k) => slowly(AT.leaving + k));
      const pointwise = Array.from({ length: 4 }, () => new Float32Array(count));
      for (let i = 0; i < count; i++) {
        const occlusion = (wide[i] > 0 ? (open[i] * far[i]) / wide[i] : 0) + near[i];
        [occlusion, ...bent([leaving[0][i], leaving[1][i], leaving[2][i]], far[i] + near[i])].forEach((v, k) => (pointwise[k][i] = v));
      }
      stored.push(...pointwise);
    }
    map = { width: unwrapped.width, height: unwrapped.height, texels: mapOf(texels, stored) };
  }
  const baked = new Map(tabled.map((batch, b) => [batch, turnedBack(unwrapped.batches[b].batch)]));
  return { batches: batches.map((batch) => baked.get(batch) ?? batch), map };
}

/** The axes a lamp traces the hemispheres around, which together cover every way its light leaves. */
const AXES = [
  [1, 0, 0],
  [-1, 0, 0],
  [0, 1, 0],
  [0, -1, 0],
  [0, 0, 1],
  [0, 0, -1],
];

/**
 * Fails on a lamp that opaque surfaces enclose, such as a bulb's sphere or a closed socket, which would light nothing:
 * one none of whose rays leaves past the contact distance, every one meeting the inside of a solid or a surface nearer.
 */
async function unenclosed(tracer: Tracer, lights: LightData[]): Promise<void> {
  const traced = await tracer.trace(Float32Array.from(lights.flatMap(({ position }) => AXES.flatMap((axis) => [...position, ...axis]))));
  // Whether some of lamp l's rays leave, a hemisphere inside a solid, its open share NaN, counting as none.
  const leaves = (l: number) => AXES.some((_, a) => traced[TRACED * (AXES.length * l + a) + AT.open] > 0);
  const enclosed = lights.find((_, l) => !leaves(l));
  if (enclosed)
    throw new Error(
      `@drawcall/mesh: lamp "${enclosed.name}" is enclosed by opaque surfaces, which shadow all its light in the bake; move it out of the mesh around it, such as just under a bulb or inside an open shade, or make that mesh's material transparent or transmissive, as glass is`,
    );
}

/**
 * The bent direction: the mean of the directions the sky's light leaves by, from their sum `leaving` over the light
 * they carry, `carried`, whose length is how alike they are, 0 for none.
 */
function bent(leaving: number[], carried: number): number[] {
  const mean = leaving.map((v) => (carried > 1e-6 ? v / carried : 0));
  const length = Math.hypot(...mean);
  return mean.map((v) => (length > 1 ? v / length : v));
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
