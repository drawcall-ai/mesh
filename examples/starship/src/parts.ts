import {
  BoxGeometry,
  BufferGeometry,
  CatmullRomCurve3,
  DataTexture,
  DoubleSide,
  ExtrudeGeometry,
  Float32BufferAttribute,
  Group,
  LinearMipmapLinearFilter,
  Mesh,
  MeshStandardMaterial,
  RepeatWrapping,
  SRGBColorSpace,
  Shape,
  Vector2,
  Vector3,
  type Material,
} from "three/webgpu";

// What the starship is built of, in metres, +z forward, its deck at y = 0: its materials, the shape of its hull, and
// the surfaces its parts are made of.

/** The hull's half width and half height along it, [z, width, height], from the stern to the nose. */
const PROFILE: [z: number, width: number, height: number][] = [
  [-21, 2.6, 2.1],
  [-16, 4, 3.1],
  [-6, 4.6, 3.3],
  [4, 4.5, 3.25],
  [9, 3.9, 2.5],
  [13.5, 2.9, 1.45],
  [18.5, 0.35, 0.12],
];
/** The stern, the bridge's back wall, where the canopy ends, and the nose. */
export const [STERN, BRIDGE, WINDSCREEN, NOSE] = [PROFILE[0][0], 4, 12.5, PROFILE[PROFILE.length - 1][0]];
const curve = new CatmullRomCurve3(PROFILE.map(([z, width, height]) => new Vector3(width, height, z)));

/** The hull's half width and half height at `z`, smoothly through its profile. */
function size(z: number): [number, number] {
  const i = Math.min(Math.max(PROFILE.filter(([key]) => key <= z).length - 1, 0), PROFILE.length - 2);
  const t = (i + (z - PROFILE[i][0]) / (PROFILE[i + 1][0] - PROFILE[i][0])) / (PROFILE.length - 1);
  const { x, y } = curve.getPoint(Math.min(Math.max(t, 0), 1));
  return [x, y];
}

/** The angle round the hull's section where the bridge's metal sides end and its canopy begins. */
export const CANOPY = 0.2;

/** The hull at angle `a` round its section, counter-clockwise from its port side at the deck, and at `z`: a superellipse, flatter beneath. */
export function hull(a: number, z: number, scale = 1): Vector3 {
  const [width, height] = size(z);
  const power = (v: number, n: number) => Math.sign(v) * Math.abs(v) ** (2 / n);
  const [c, s] = [Math.cos(a), Math.sin(a)];
  const [x, y] = s >= 0 ? [power(c, 2.8), power(s, 2.8)] : [power(c, 3.2), power(s, 3.2) * 0.62];
  return new Vector3(x * width * scale, y * height * scale, z);
}

/** The metres one tile of the panelling covers. */
const TILE = 10;

/**
 * A surface through `point(u, v)` for u and v from 0 to 1, `nu` by `nv` quads, smooth or `flat`, facing along u × v,
 * or against it `inward`, its texture coordinates in tiles of the panelling of the metres `uv` gives, or else of the
 * distance along it.
 */
export function surface(
  nu: number,
  nv: number,
  point: (u: number, v: number) => Vector3,
  { inward = false, flat = false, uv }: { inward?: boolean; flat?: boolean; uv?: (u: number, v: number) => [number, number] } = {},
): BufferGeometry {
  const grid = Array.from({ length: nv + 1 }, (_, j) => Array.from({ length: nu + 1 }, (_, i) => point(i / nu, j / nv)));
  const positions: number[] = [];
  const uvs: number[] = [];
  const along = grid[0].map(() => 0);
  grid.forEach((row, j) => {
    let across = 0;
    row.forEach((p, i) => {
      if (i) across += p.distanceTo(row[i - 1]);
      if (j) along[i] += p.distanceTo(grid[j - 1][i]);
      positions.push(p.x, p.y, p.z);
      uvs.push(...(uv ? uv(i / nu, j / nv) : [across, along[i]]).map((metres) => metres / TILE));
    });
  });
  const index: number[] = [];
  for (let j = 0; j < nv; j++)
    for (let i = 0; i < nu; i++) {
      const [a, b, c, d] = [j * (nu + 1) + i, j * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i, (j + 1) * (nu + 1) + i + 1];
      index.push(...(inward ? [a, d, b, a, c, d] : [a, b, d, a, d, c]));
    }
  const geometry = new BufferGeometry()
    .setAttribute("position", new Float32BufferAttribute(positions, 3))
    .setAttribute("uv", new Float32BufferAttribute(uvs, 2));
  geometry.setIndex(index);
  const shaded = flat ? geometry.toNonIndexed() : geometry;
  shaded.computeVertexNormals();
  return shaded;
}

/**
 * A surface of the hull from angle `a0` to `a1` and from `z0` to `z1`, `scale` times as wide, facing out or `inward`,
 * its panelling in line with the rest of the hull's.
 */
export function skin(a0: number, a1: number, z0: number, z1: number, { scale = 1, inward = false } = {}): BufferGeometry {
  const [a, z] = [(u: number) => a0 + (a1 - a0) * u, (v: number) => z0 + (z1 - z0) * v];
  const uv = (u: number, v: number): [number, number] => [a(u) * 3.6, z(v)];
  return surface(Math.max(1, Math.ceil(Math.abs(a1 - a0) / 0.08)), Math.max(1, Math.ceil((z1 - z0) / 0.6)), (u, v) => hull(a(u), z(v), scale), { inward, uv });
}

/** A surface lathed round the z axis through `profile`, [radius, z] each, which runs aft. */
export const lathe = (profile: [number, number][], segments = 40, inward = false) =>
  surface(
    segments,
    profile.length - 1,
    (u, v) => {
      const [r, z] = profile[Math.round(v * (profile.length - 1))];
      return new Vector3(-Math.cos(u * 2 * Math.PI) * r, Math.sin(u * 2 * Math.PI) * r, z);
    },
    { inward },
  );

/**
 * A tapered aerofoil from `root` to `tip`, the points of its leading edge, of chord `chord` and thickness `thickness`
 * at each, its chord running aft and its thickness along `across`.
 */
export function foil(root: Vector3, tip: Vector3, chord: [number, number], thickness: [number, number], across: Vector3): BufferGeometry {
  const span = tip.clone().sub(root);
  return surface(
    32,
    10,
    (u, v) => {
      const a = u * 2 * Math.PI;
      // From the leading edge, 0, to the trailing edge, 1, its thickness greatest a third of the way.
      const p = (1 - Math.cos(a)) / 2;
      const half = Math.sign(Math.sin(a)) * 1.3 * Math.sqrt(p) * (1 - p) * (thickness[0] + (thickness[1] - thickness[0]) * v);
      const length = chord[0] + (chord[1] - chord[0]) * v;
      return root
        .clone()
        .addScaledVector(span, v)
        .add(new Vector3(0, 0, -p * length))
        .addScaledVector(across, half);
    },
    { inward: new Vector3(0, 0, -1).cross(span).dot(across) < 0 },
  );
}

/** A deterministic random number generator, mulberry32. */
export function random(seed: number): () => number {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * The hull's panelling, `TILE` metres a tile: plates of slightly differing tones parted by grooves, some with a hatch
 * inset or rows of rivets, as a colour map to tint and a normal map.
 */
function panelling(size = 512): { map: DataTexture; normalMap: DataTexture } {
  const next = random(11);
  const height = new Float32Array(size * size);
  const tone = new Float32Array(size * size);
  const at = (x: number, y: number) => ((y + size) % size) * size + ((x + size) % size);
  const plate = (x0: number, y0: number, x1: number, y1: number) => {
    const [w, h] = [x1 - x0, y1 - y0];
    if (Math.max(w, h) > 200 || (Math.max(w, h) > 64 && next() < 0.6)) {
      const along = w > h;
      const cut = 8 * Math.round(((along ? w : h) * (0.3 + 0.4 * next())) / 8);
      if (along) [plate(x0, y0, x0 + cut, y1), plate(x0 + cut, y0, x1, y1)];
      else [plate(x0, y0, x1, y0 + cut), plate(x0, y0 + cut, x1, y1)];
      return;
    }
    const shade = 0.88 + 0.12 * next();
    const hatch = w > 40 && h > 40 && next() < 0.3;
    const rivets = next() < 0.35;
    for (let y = y0; y < y1; y++)
      for (let x = x0; x < x1; x++) {
        const edge = Math.min(x - x0, y - y0, x1 - 1 - x, y1 - 1 - y);
        const inset = hatch && edge === 8;
        const rivet = rivets && edge === 3 && (x + y) % 8 < 1;
        tone[at(x, y)] = edge < 1 ? 0.6 : inset ? 0.7 : hatch && edge > 8 ? shade * 0.95 : shade;
        height[at(x, y)] = edge < 1 ? -1 : inset ? -0.6 : rivet ? 0.4 : 0;
      }
  };
  plate(0, 0, size, size);
  const color = new Uint8Array(size * size * 4);
  const normal = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++) {
      const i = at(x, y);
      const value = Math.round(255 * tone[i] * (0.97 + 0.03 * next()));
      color.set([value, value, value, 255], 4 * i);
      const [dx, dy] = [height[at(x + 1, y)] - height[at(x - 1, y)], height[at(x, y + 1)] - height[at(x, y - 1)]];
      const n = new Vector3(-dx, -dy, 2).normalize();
      normal.set([(n.x * 0.5 + 0.5) * 255, (n.y * 0.5 + 0.5) * 255, (n.z * 0.5 + 0.5) * 255, 255], 4 * i);
    }
  const texture = (data: Uint8Array<ArrayBuffer>, name: string) => {
    const map = new DataTexture(data, size, size);
    Object.assign(map, { name, wrapS: RepeatWrapping, wrapT: RepeatWrapping, minFilter: LinearMipmapLinearFilter, generateMipmaps: true, anisotropy: 8 });
    map.needsUpdate = true;
    return map;
  };
  const map = texture(color, "panelling");
  map.colorSpace = SRGBColorSpace;
  return { map, normalMap: texture(normal, "panelling normals") };
}

/** Lamps' colours: a warm white, and the cyan of the ship's screens and strips. */
export const WARM = "#ffcf9a";
export const CYAN = "#4fdcff";

const standard = (name: string, color: string, metalness: number, roughness: number, extra: Partial<MeshStandardMaterial> = {}) =>
  new MeshStandardMaterial({ name, color, metalness, roughness, ...extra });
/** A surface glowing `color` with a radiance of `intensity`, in the units of the star's irradiance of 4. */
const glow = (name: string, color: string, intensity: number) =>
  new MeshStandardMaterial({ name, color: "#101214", emissive: color, emissiveIntensity: intensity, roughness: 0.4 });
const panels = panelling();
const panelled = (name: string, color: string, metalness: number, roughness: number) => standard(name, color, metalness, roughness, panels);

export const materials = {
  hull: panelled("hull", "#c4c8cc", 0.3, 0.5),
  plates: [panelled("plate light", "#d8dadc", 0.3, 0.45), panelled("plate", "#b0b5ba", 0.35, 0.5)],
  livery: panelled("livery", "#d4582a", 0.25, 0.4),
  engine: panelled("engine", "#5a6067", 0.4, 0.45),
  dark: standard("dark metal", "#24282d", 0.85, 0.4),
  core: glow("engine core", "#d6f6ff", 14),
  nozzle: glow("engine nozzle", "#2f7dff", 4),
  ring: glow("engine ring", "#46b4ff", 8),
  port: glow("port light", "#ff3a2a", 30),
  starboard: glow("starboard light", "#3aff8a", 30),
  windows: glow("windows", WARM, 3),
  glass: standard("glass", "#06101a", 0, 0.04, { transparent: true, opacity: 0.2 }),
  rib: standard("rib", "#30353b", 0.8, 0.35),
  floor: panelled("floor", "#3a3f45", 0.3, 0.7),
  wall: panelled("wall", "#9da3a9", 0.1, 0.5),
  panel: panelled("panel", "#6f767d", 0.4, 0.45),
  frame: standard("frame", "#454b53", 0.75, 0.32),
  console: standard("console", "#22262c", 0.4, 0.4),
  seat: standard("seat", "#6e4631", 0.05, 0.65),
  screen: glow("screen", CYAN, 2),
  amber: glow("amber screen", "#ffa646", 2),
  strip: glow("light strip", CYAN, 3),
  fixture: glow("ceiling light", WARM, 4),
};
materials.hull.shadowSide = DoubleSide;

/** A box `width` by `height` from `a` to `b`, its height along `up`. */
export function beam(a: Vector3, b: Vector3, width: number, height: number, material: Material, up = new Vector3(0, 1, 0)): Mesh {
  const mesh = new Mesh(new BoxGeometry(width, height, a.distanceTo(b)), material);
  mesh.position.copy(a).add(b).multiplyScalar(0.5);
  mesh.up.copy(up);
  mesh.lookAt(b);
  return mesh;
}

/** Beams `width` by `depth` along the polyline `points`, their depth facing away from the hull's axis. */
export const rib = (points: Vector3[], width: number, depth: number, material: Material) =>
  new Group().add(...points.slice(1).map((b, i) => beam(points[i], b, width, depth, material, points[i].clone().setZ(0))));

/** A box of `size` at `position`. */
export function box(size: [number, number, number], position: [number, number, number], material: Material): Mesh {
  const mesh = new Mesh(new BoxGeometry(...size), material);
  mesh.position.set(...position);
  return mesh;
}

/** The outline `points` ([across, up]) extruded `depth`, centred on its depth. */
export function slab(points: [number, number][], depth: number): ExtrudeGeometry {
  const geometry = new ExtrudeGeometry(new Shape(points.map(([x, y]) => new Vector2(x, y))), { depth, bevelEnabled: false });
  return geometry.translate(0, 0, -depth / 2);
}

/** Meshes of `group` cast and receive the star's shadows; the canopy's glass, tinted against the star, casts but does not receive. */
export function shadowed(group: Group): Group {
  group.traverse((node) => {
    if (!(node instanceof Mesh)) return;
    node.castShadow = true;
    node.receiveShadow = node.material !== materials.glass;
  });
  return group;
}

/** The hull's section over the deck at `z`, `scale` times as wide, in x and y. */
export const outline = (z: number, scale = 1) =>
  new Shape(Array.from({ length: 33 }, (_, i) => hull((i / 32) * Math.PI, z, scale)).map(({ x, y }) => new Vector2(x, y)));

/** The deck under the canopy, as wide as the hull there, from the bridge's back wall to the nose, in x and -z. */
export function deck(): Shape {
  const right = Array.from({ length: 25 }, (_, i) => hull(0, BRIDGE + ((NOSE - BRIDGE) * i) / 24)).map(({ x, z }) => new Vector2(x, -z));
  return new Shape([...right, ...right.reverse().map(({ x, y }) => new Vector2(-x, y))]);
}
