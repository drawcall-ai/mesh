import {
  BoxGeometry,
  BufferGeometry,
  DoubleSide,
  ExtrudeGeometry,
  Float32BufferAttribute,
  Group,
  Mesh,
  MeshStandardMaterial,
  Shape,
  Vector2,
  Vector3,
  type Material,
} from "three/webgpu";

// What the starship is built of, in metres, +z forward, its deck at y = 0: its materials, the hull's section and
// stations, and the shapes its parts are made from.

/** The hull's cross-section, counter-clockwise from its starboard side at the deck, as shares of its half width and half height. */
export const SECTION: [number, number][] = [
  [1, 0],
  [0.96, 0.28],
  [0.55, 0.88],
  [0.22, 1],
  [-0.22, 1],
  [-0.55, 0.88],
  [-0.96, 0.28],
  [-1, 0],
  [-0.9, -0.38],
  [-0.42, -0.86],
  [0.42, -0.86],
  [0.9, -0.38],
];
/** The section over the deck; at the nose its sides are metal and the rest the canopy's glass. */
export const UPPER = SECTION.slice(0, 8);
export const SIDES = [UPPER.slice(0, 2), UPPER.slice(-2)];
export const CANOPY = UPPER.slice(1, -1);
/** The section under the deck. */
export const LOWER = [...SECTION.slice(7), SECTION[0]];

/** A station along the hull: where it is along z, and the section's half width and half height there. */
export type Station = [z: number, width: number, height: number];
/** The hull aft of the bridge, and the nose, the bridge under its canopy, from the bridge's back wall at z = 4. */
export const HULL: Station[] = [
  [-22, 4.6, 2.8],
  [-17, 6, 3.4],
  [-4, 6, 3.4],
  [4, 5, 3.2],
];
export const NOSE: Station[] = [
  [4, 5, 3.2],
  [6.5, 4.7, 2.85],
  [9, 4.2, 2.45],
  [11, 3.5, 1.95],
  [13, 2.4, 1.25],
  [15.5, 0.4, 0.25],
];

/** Lamps' colours: a warm white, and the cyan of the ship's screens and strips. */
export const WARM = "#ffcf9a";
export const CYAN = "#4fdcff";

const standard = (name: string, color: string, metalness: number, roughness: number, extra: Partial<MeshStandardMaterial> = {}) =>
  new MeshStandardMaterial({ name, color, metalness, roughness, ...extra });
/** A surface glowing `color` with a radiance of `intensity`, in the units of the star's irradiance of 4. */
const glow = (name: string, color: string, intensity: number) =>
  new MeshStandardMaterial({ name, color: "#101214", emissive: color, emissiveIntensity: intensity, roughness: 0.4 });

export const materials = {
  hull: standard("hull", "#2b2f35", 0.7, 0.45, { shadowSide: DoubleSide }),
  plates: [standard("plate", "#9ba1a7", 0.45, 0.42), standard("plate light", "#a9aeb2", 0.45, 0.42), standard("plate dark", "#8a9097", 0.45, 0.42)],
  livery: standard("livery", "#d0582c", 0.25, 0.4),
  engine: standard("engine", "#3d4248", 0.9, 0.35),
  core: glow("engine core", "#bdf0ff", 12),
  nozzle: glow("engine nozzle", "#2f7dff", 2.5),
  ring: glow("engine ring", "#46b4ff", 10),
  port: glow("port light", "#ff3a2a", 30),
  starboard: glow("starboard light", "#3aff8a", 30),
  windows: glow("windows", WARM, 3),
  glass: standard("glass", "#06101a", 0, 0.04, { transparent: true, opacity: 0.18 }),
  rib: standard("rib", "#3a4047", 0.8, 0.35),
  floor: standard("floor", "#2e3237", 0.6, 0.38),
  wall: standard("wall", "#9da3a9", 0.1, 0.45),
  panel: standard("panel", "#6f767d", 0.5, 0.4),
  frame: standard("frame", "#454b53", 0.75, 0.32),
  console: standard("console", "#22262c", 0.4, 0.4),
  seat: standard("seat", "#6e4631", 0.05, 0.65),
  screen: glow("screen", CYAN, 2),
  amber: glow("amber screen", "#ffa646", 2),
  strip: glow("light strip", CYAN, 3),
  fixture: glow("ceiling light", WARM, 4),
};

/** A deterministic random number generator, mulberry32. */
export function random(seed: number): () => number {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Point `[x, y]` of a section at `station`, `scale` times as wide. */
export const point = ([x, y]: [number, number], [z, w, h]: Station, scale = 1) => new Vector3(x * w * scale, y * h * scale, z);

/** Faceted faces through `stations` of the polyline `section`, facing out, or in for `inward`, each `scale` times as wide. */
export function loft(section: [number, number][], stations: Station[], { inward = false, scale = 1 } = {}): BufferGeometry {
  const positions: number[] = [];
  for (let s = 0; s + 1 < stations.length; s++)
    for (let i = 0; i + 1 < section.length; i++) {
      const [a, b] = [point(section[i], stations[s], scale), point(section[i + 1], stations[s], scale)];
      const [c, d] = [point(section[i + 1], stations[s + 1], scale), point(section[i], stations[s + 1], scale)];
      for (const v of inward ? [a, c, b, a, d, c] : [a, b, c, a, c, d]) positions.push(v.x, v.y, v.z);
    }
  const geometry = new BufferGeometry().setAttribute("position", new Float32BufferAttribute(positions, 3));
  geometry.computeVertexNormals();
  return geometry;
}

/** A box `width` by `height` from `a` to `b`, its height along `up`. */
export function beam(a: Vector3, b: Vector3, width: number, height: number, material: Material, up = new Vector3(0, 1, 0)): Mesh {
  const mesh = new Mesh(new BoxGeometry(width, height, a.distanceTo(b)), material);
  mesh.position.copy(a).add(b).multiplyScalar(0.5);
  mesh.up.copy(up);
  mesh.lookAt(b);
  return mesh;
}

/** A box of `size` at `position`. */
export function box(size: [number, number, number], position: [number, number, number], material: Material): Mesh {
  const mesh = new Mesh(new BoxGeometry(...size), material);
  mesh.position.set(...position);
  return mesh;
}

/** The outline `points` ([across, up]) extruded `depth`, with edges bevelled by `bevel`, centred on its depth. */
export function slab(points: [number, number][], depth: number, bevel = 0): ExtrudeGeometry {
  const shape = new Shape(points.map(([x, y]) => new Vector2(x, y)));
  const geometry = new ExtrudeGeometry(shape, { depth, bevelEnabled: bevel > 0, bevelSize: bevel, bevelThickness: bevel, bevelSegments: 1 });
  return geometry.translate(0, 0, -depth / 2);
}

/** Meshes of `group` cast and receive the star's shadows, but glass. */
export function shadowed(group: Group): Group {
  group.traverse((node) => {
    if (node instanceof Mesh) node.castShadow = node.receiveShadow = node.material !== materials.glass;
  });
  return group;
}

/** The outline of `section` at `station`, in x and y. */
export const outline = (section: [number, number][], [, width, height]: Station) => new Shape(section.map(([x, y]) => new Vector2(x * width, y * height)));

/** The deck under the canopy, as wide as the hull there, from the bridge's back wall to the nose, in x and -z. */
export function deck(): Shape {
  const right = NOSE.map(([z, w]) => new Vector2(w, -z));
  return new Shape([...right, ...right.reverse().map(({ x, y }) => new Vector2(-x, y))]);
}
