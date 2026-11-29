import { normalView, positionViewDirection, uv, vec3 } from "three/tsl";
import {
  AdditiveBlending,
  ConeGeometry,
  CylinderGeometry,
  DoubleSide,
  Group,
  LatheGeometry,
  Mesh,
  MeshBasicNodeMaterial,
  ShapeGeometry,
  Vector2,
  Vector3,
} from "three/webgpu";
import {
  CANOPY,
  HULL,
  LOWER,
  NOSE,
  SECTION,
  SIDES,
  UPPER,
  beam,
  box,
  deck,
  loft,
  materials,
  outline,
  point,
  random,
  shadowed,
  slab,
  type Station,
} from "./parts.ts";

// The starship's outside: a faceted hull of some hundreds of plates, a glass canopy over the bridge at its nose, swept
// wings carrying two nacelles, a dorsal fin and a main engine, and its lights.

/** The ship's outside, its faces seen from outside, glowing at its engines, windows and navigation lights. */
export function outside(): Group {
  const next = random(7);
  const ship = new Group();
  const hull = new Mesh(loft([...SECTION, SECTION[0]], HULL), materials.hull);
  const chin = new Mesh(loft(LOWER, NOSE), materials.hull);
  const sides = SIDES.map((side) => new Mesh(loft(side, NOSE), materials.hull));
  const glass = new Mesh(loft(CANOPY, NOSE, { scale: 0.995 }), materials.glass);
  // Closing the hull behind the canopy and under the bridge's floor, each a hair behind the inside's face there.
  const bulkhead = new Mesh(new ShapeGeometry(outline(UPPER, NOSE[0])), materials.hull);
  bulkhead.position.z = 3.95;
  const floor = new Mesh(new ShapeGeometry(deck()).rotateX(-Math.PI / 2), materials.hull);
  floor.position.y = -0.05;
  const stern = new Mesh(new ShapeGeometry(outline(SECTION, HULL[0])).rotateY(Math.PI), materials.hull);
  stern.position.z = HULL[0][0];
  ship.add(hull, chin, ...sides, glass, bulkhead, floor, stern, plates(HULL, next), ribs(1.025, 0.14));
  // Swept wings with a nacelle at each tip, a dorsal fin, and the main engine.
  for (const side of [-1, 1]) {
    const wing = new Mesh(
      slab(
        [
          [5.2 * side, 4],
          [5.2 * side, 19.5],
          [11.2 * side, 19.6],
          [11.2 * side, 12.5],
        ],
        0.3,
        0.06,
      ).rotateX(-Math.PI / 2),
      materials.plates[0],
    );
    wing.position.y = -0.7;
    ship.add(wing, beam(new Vector3(side * 5.6, -0.47, -6), new Vector3(side * 10.2, -0.47, -14.2), 0.4, 0.04, materials.livery));
    ship.add(engine(new Vector3(side * 11.2, -0.6, -6.5), 1.35, 14));
    ship.add(box([0.22, 0.22, 0.22], [side * 11.2, 0.85, -7.2], side < 0 ? materials.port : materials.starboard));
  }
  const fin = new Mesh(
    slab(
      [
        [11, 0],
        [20, 0],
        [21.6, 2.2],
        [18.6, 2.2],
      ],
      0.3,
      0.06,
    ).rotateY(Math.PI / 2),
    materials.plates[2],
  );
  fin.position.y = 3.3;
  // A spine along the back from the canopy to the fin, striped in the livery.
  ship.add(fin, beam(new Vector3(0, 3.42, 2), new Vector3(0, 3.42, -19), 1.3, 0.3, materials.plates[2]));
  ship.add(beam(new Vector3(0, 3.58, 1.5), new Vector3(0, 3.58, -18.5), 0.3, 0.04, materials.livery));
  ship.add(engine(new Vector3(0, 0, -21.8), 2.3, 4.5));
  // Lit windows along each side, radiators on the back, and sensors.
  for (let i = 0; i < 12; i++) for (const side of [-1, 1]) ship.add(box([0.12, 0.3, 0.75], [side * 5.98, 0.5, -15.5 + i * 1.5], materials.windows));
  for (let i = 0; i < 5; i++) for (const side of [-1, 1]) ship.add(box([1.6, 0.08, 1.1], [side * 3, 3.55, -2.5 - i * 1.5], materials.plates[2]));
  for (const [x, z, r, h] of [
    [1.4, 1, 0.16, 0.9],
    [-1.6, -1.5, 0.1, 1.5],
    [2.2, -2.5, 0.28, 0.35],
  ]) {
    const sensor = new Mesh(new CylinderGeometry(r, r * 1.3, h, 12), materials.engine);
    sensor.position.set(x, 3.5 + h / 2, z);
    ship.add(sensor);
  }
  return shadowed(ship);
}

/**
 * The canopy's frame, `scale` times as wide as the glass and `depth` deep: ribs round it at every other station, and
 * along its edges and its roof's.
 */
export function ribs(scale: number, depth: number): Group {
  const group = new Group();
  const rib = (a: Vector3, b: Vector3, up: Vector3) => group.add(beam(a, b, 0.14, depth, materials.rib, up));
  for (const s of [0, 2, 4])
    for (let i = 0; i + 1 < CANOPY.length; i++) rib(point(CANOPY[i], NOSE[s], scale), point(CANOPY[i + 1], NOSE[s], scale), new Vector3(0, 0, 1));
  for (const i of [0, 2, 3, 5])
    for (let s = 0; s + 1 < NOSE.length; s++) {
      const a = point(CANOPY[i], NOSE[s], scale);
      rib(a, point(CANOPY[i], NOSE[s + 1], scale), a.clone().setZ(0));
    }
  return group;
}

/**
 * Plates on each face of the hull between `stations`, a metre and a half across and of random lengths, a few left out
 * to show the dark hull between them, in three tones of metal, the upper sides' in the livery; and here and there a
 * dark block standing proud of them.
 */
function plates(stations: Station[], next: () => number): Group {
  const group = new Group();
  for (let s = 0; s + 1 < stations.length; s++)
    for (let i = 0; i < SECTION.length; i++) {
      const [p, q] = [SECTION[i], SECTION[(i + 1) % SECTION.length]];
      const [a, b, c, d] = [point(p, stations[s]), point(q, stations[s]), point(q, stations[s + 1]), point(p, stations[s + 1])];
      const across = Math.max(1, Math.round(a.distanceTo(b) / 1.6));
      const forward = d.clone().sub(a).normalize();
      const normal = b.clone().sub(a).cross(forward).normalize();
      const livery = i === 0 || i === 6;
      for (let x = 0; x < across; x++) {
        const u = (x + 0.5) / across;
        const [start, end] = [a.clone().lerp(b, u), d.clone().lerp(c, u)];
        const width = a.distanceTo(b) / across - 0.08;
        for (let from = 0, length = start.distanceTo(end); from < length - 0.5;) {
          const to = Math.min(length, from + (livery ? 2.4 : 0.8 + 2.4 * next()));
          const block = !livery && next() < 0.08;
          const material = livery ? materials.livery : block ? materials.engine : materials.plates[Math.floor(next() * 3)];
          const lift = block ? 0.12 + 0.2 * next() : 0.03 + 0.03 * next();
          const [p0, p1] = [from + 0.04, to - 0.04].map((t) => start.clone().addScaledVector(forward, t).addScaledVector(normal, lift));
          if (livery || next() > 0.04) group.add(beam(p0, p1, block ? width * 0.6 : width, block ? lift * 2 : 0.06, material, normal));
          from = to;
        }
      }
    }
  return group;
}

/** A lathed engine of `radius` and `length` pointing aft from `at`, glowing at its nozzle and round its rings. */
function engine(at: Vector3, radius: number, length: number): Group {
  const profile = [
    [0.45, 0],
    [0.9, 0.04],
    [1, 0.18],
    [1, 0.75],
    [0.86, 0.92],
    [0.78, 1],
    [0.7, 1],
  ]
    .reverse()
    .map(([r, y]) => new Vector2(r * radius, y * length));
  const body = new Mesh(new LatheGeometry(profile, 32).rotateX(-Math.PI / 2), materials.engine);
  // The nozzle, deep blue round a white-hot core.
  const group = new Group().add(body);
  for (const [share, material, z] of [
    [0.7, materials.nozzle, 0.6],
    [0.32, materials.core, 0.55],
  ] as const) {
    const disc = new Mesh(new CylinderGeometry(radius * share, radius * share, 0.04, 32).rotateX(Math.PI / 2), material);
    disc.position.z = -length + z;
    group.add(disc);
  }
  for (const z of [0.3, 0.6]) {
    const ring = new Mesh(new CylinderGeometry(radius * 1.015, radius * 1.015, 0.1, 32, 1, true).rotateX(Math.PI / 2), materials.ring);
    ring.position.z = -z * length;
    group.add(ring);
  }
  group.position.copy(at);
  return group;
}

/**
 * The engines' exhaust, which the merged mesh cannot hold, as it is added to what is behind it: a cone of light aft of
 * each nozzle, brightest along its axis and fading with distance.
 */
export function exhaust(): Group {
  const group = new Group();
  const material = new MeshBasicNodeMaterial({ transparent: true, blending: AdditiveBlending, depthWrite: false, side: DoubleSide });
  const facing = normalView.dot(positionViewDirection.negate()).abs();
  material.colorNode = vec3(0.3, 0.65, 1).mul(uv().y.pow(2.5).mul(facing.pow(2)).mul(1.2));
  for (const [x, y, z, radius, length] of [
    [-11.2, -0.6, -20.4, 0.95, 5],
    [11.2, -0.6, -20.4, 0.95, 5],
    [0, 0, -26.2, 1.6, 7],
  ]) {
    const cone = new Mesh(new ConeGeometry(radius, length, 32, 1, true).rotateX(-Math.PI / 2), material);
    cone.position.set(x, y, z - length / 2);
    group.add(cone);
  }
  return group;
}
