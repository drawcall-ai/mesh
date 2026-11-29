import { cameraPosition, normalWorld, positionGeometry, positionWorld, vec3 } from "three/tsl";
import {
  AdditiveBlending,
  BoxGeometry,
  CircleGeometry,
  DoubleSide,
  Group,
  Mesh,
  MeshBasicNodeMaterial,
  ShapeGeometry,
  Vector3,
  type BufferGeometry,
  type Material,
} from "three/webgpu";
import { BRIDGE, CANOPY, NOSE, STERN, WINDSCREEN, deck, foil, hull, lathe, materials, outline, random, rib, shadowed, skin, surface } from "./parts.ts";

// The starship's outside: a smooth hull tapering to a glass canopy over the bridge at its nose, clad in plates, with
// swept wings carrying two engines, a dorsal fin, the main engine, and its lights.

/** Where the engines are, aft from their intakes: the wings' two and the main engine, [x, y, z, radius, length]. */
const ENGINES: [number, number, number, number, number][] = [
  [-10.4, -0.75, -4, 1.05, 12.5],
  [10.4, -0.75, -4, 1.05, 12.5],
  [0, 0.3, -19.5, 1.9, 4],
];

/** The ship's outside, its faces seen from outside, glowing at its engines, windows and navigation lights. */
export function outside(): Group {
  const ship = new Group();
  const { PI } = Math;
  const add = (geometry: BufferGeometry, material: Material) => ship.add(new Mesh(geometry, material));
  // The hull, its metal sides and chin along the bridge, and the canopy's glass.
  add(skin(0, 2 * PI, STERN, BRIDGE), materials.hull);
  for (const [a0, a1] of [
    [0, CANOPY],
    [PI - CANOPY, 2 * PI],
  ])
    add(skin(a0, a1, BRIDGE, NOSE), materials.hull);
  add(skin(CANOPY, PI - CANOPY, BRIDGE, WINDSCREEN, { scale: 0.995 }), materials.glass);
  add(skin(CANOPY, PI - CANOPY, WINDSCREEN, NOSE), materials.hull);
  ship.add(canopyFrame(1.012, 0.12));
  // Closing the hull behind the canopy and under the bridge's floor, each a hair behind the inside's face there, and at the stern.
  const bulkhead = new Mesh(new ShapeGeometry(outline(BRIDGE)), materials.hull);
  bulkhead.position.z = BRIDGE - 0.05;
  const floor = new Mesh(new ShapeGeometry(deck()).rotateX(-PI / 2), materials.hull);
  floor.position.y = -0.05;
  const stern = new Mesh(new CircleGeometry(2.6, 32).rotateY(PI), materials.dark);
  stern.position.set(0, 0.3, STERN + 0.4);
  ship.add(bulkhead, floor, stern, plates());
  // A spine along the back from the canopy to the fin, a livery stripe along each flank, and lit windows above it.
  const spine = (u: number, v: number) => hull(PI / 2 + 0.28 - 0.56 * u, 2.5 - 17 * v, 1 + 0.07 * Math.sin(PI * u) * Math.sin(PI * v) ** 0.3);
  add(surface(12, 34, spine), materials.plates[0]);
  for (const side of [0, PI]) {
    const a = side ? PI - 0.62 : 0.5;
    add(skin(a, a + 0.07, -17, 9.5, { scale: 1.012 }), materials.livery);
    for (let z = -14; z < 1; z += 1.4) ship.add(onHull(side ? PI - 0.3 : 0.3, z, [0.32, 0.75, 0.06], materials.windows));
  }
  // Swept wings with an engine at each tip, a dorsal fin, and the main engine.
  for (const side of [-1, 1]) {
    add(foil(new Vector3(side * 3, -0.7, 8), new Vector3(side * 10.4, -0.75, -7), [17, 4.5], [0.9, 0.3], new Vector3(0, 1, 0)), materials.hull);
    add(foil(new Vector3(side * 11.2, -0.6, -10), new Vector3(side * 13.4, 0.2, -13.5), [4.5, 2], [0.2, 0.1], new Vector3(0, 1, 0)), materials.livery);
    const light = new Mesh(new CircleGeometry(0.16, 16), side < 0 ? materials.starboard : materials.port);
    light.position.set(side * 13.42, 0.23, -13.7);
    light.rotation.y = (side * PI) / 2;
    ship.add(light);
  }
  add(foil(new Vector3(0, 2.8, -4.5), new Vector3(0, 6.6, -13.5), [11, 3.4], [0.5, 0.18], new Vector3(1, 0, 0)), materials.plates[0]);
  for (const [x, y, z, radius, length] of ENGINES) ship.add(engine(new Vector3(x, y, z), radius, length, x === 0));
  // Sensors and vents along the back, and blocks of thrusters fore and aft.
  for (const [a, z, size] of [
    [PI / 2 + 0.25, 1.5, [0.5, 0.5, 0.25]],
    [PI / 2 - 0.3, 0.5, [0.3, 0.3, 0.9]],
    [PI / 2, 2.6, [0.6, 0.1, 0.6]],
  ] as const)
    ship.add(onHull(a, z, [...size], materials.engine));
  for (let i = 0; i < 6; i++) for (const a of [PI / 2 - 0.42, PI / 2 + 0.42]) ship.add(onHull(a, -1.5 - i * 1.6, [1.1, 0.8, 0.08], materials.engine));
  for (const [a, z] of [
    [0.05, 6],
    [PI - 0.05, 6],
    [0.1, -15],
    [PI - 0.1, -15],
    [-PI / 2 + 0.6, 3],
    [-PI / 2 - 0.6, 3],
  ])
    ship.add(onHull(a, z, [0.5, 0.5, 0.35], materials.engine), onHull(a, z, [0.3, 0.3, 0.42], materials.dark));
  return shadowed(ship);
}

/** A box of `size` [across, along, out] standing out of the hull at angle `a` and `z`, square to it. */
function onHull(a: number, z: number, [across, along, out]: [number, number, number], material: Material): Mesh {
  const at = hull(a, z);
  const normal = hull(a + 0.01, z)
    .sub(hull(a - 0.01, z))
    .cross(new Vector3(0, 0, 1))
    .normalize();
  const mesh = new Mesh(new BoxGeometry(across, along, out), material);
  mesh.up.set(0, 0, 1);
  mesh.position.copy(at).addScaledVector(normal, out / 2 - 0.02);
  mesh.lookAt(mesh.position.clone().add(normal));
  return mesh;
}

/**
 * The canopy's frame, `scale` times as wide as the glass and `depth` deep: arches across it every 2.5 m, and ribs
 * along it, at its edges and either side of its crown.
 */
export function canopyFrame(scale: number, depth: number): Group {
  const group = new Group();
  const { PI } = Math;
  for (const z of [BRIDGE + 0.1, 6.9, 9.7, WINDSCREEN])
    group.add(
      rib(
        Array.from({ length: 17 }, (_, i) => hull(CANOPY + ((PI - 2 * CANOPY) * i) / 16, z, scale)),
        0.14,
        depth,
        materials.rib,
      ),
    );
  for (const a of [CANOPY, PI / 2 - 0.45, PI / 2 + 0.45, PI - CANOPY])
    group.add(
      rib(
        Array.from({ length: 21 }, (_, i) => hull(a, BRIDGE + ((WINDSCREEN - BRIDGE) * i) / 20, scale)),
        0.14,
        depth,
        materials.rib,
      ),
    );
  return group;
}

/**
 * Plates over the hull aft of the bridge, a band of the section across and a few metres long, a few left out, in
 * two tones: the hull's own panelling, raised.
 */
function plates(): Group {
  const next = random(7);
  const group = new Group();
  const bands = 16;
  for (let b = 0; b < bands; b++) {
    const [a0, a1] = [(b / bands) * 2 * Math.PI, ((b + 1) / bands) * 2 * Math.PI];
    for (let z = STERN + 1; z < BRIDGE - 1;) {
      const end = Math.min(BRIDGE - 0.4, z + 1.5 + 3.5 * next());
      if (next() < 0.7) group.add(new Mesh(skin(a0 + 0.012, a1 - 0.012, z + 0.05, end - 0.05, { scale: 1.006 }), materials.plates[Math.floor(next() * 2)]));
      z = end;
    }
  }
  return group;
}

/**
 * An engine of `radius` and `length` running aft from `at`: a lathed housing, a band glowing round it, and a nozzle
 * glowing deep blue round a white-hot core; with an intake at its front unless it is `mounted` on the hull.
 */
function engine(at: Vector3, radius: number, length: number, mounted: boolean): Group {
  const shape = (profile: [number, number][], inward = false) =>
    lathe(
      profile.map(([r, z]) => [r * radius, -z * length]),
      40,
      inward,
    );
  const group = new Group().add(
    new Mesh(
      shape([
        [0.84, 0],
        [0.97, 0.02],
        [1, 0.08],
        [1, 0.4],
        [0.95, 0.4],
      ]),
      materials.plates[0],
    ),
    new Mesh(
      shape([
        [0.94, 0.4],
        [0.94, 0.46],
      ]),
      materials.ring,
    ),
    new Mesh(
      shape([
        [0.95, 0.46],
        [1, 0.46],
        [1, 0.7],
        [0.93, 0.88],
        [0.86, 1],
        [0.8, 1],
      ]),
      materials.plates[0],
    ),
    // The nozzle's bell, and its glowing lip and core.
    new Mesh(
      shape(
        [
          [0.8, 1],
          [0.7, 0.95],
          [0.5, 0.9],
        ],
        true,
      ),
      materials.dark,
    ),
    new Mesh(
      shape([
        [0.8, 1.002],
        [0.86, 1.002],
      ]),
      materials.nozzle,
    ),
  );
  const core = new Mesh(new CircleGeometry(radius * 0.5, 32).rotateY(Math.PI), materials.core);
  core.position.z = -0.9 * length;
  group.add(core);
  if (!mounted) {
    group.add(
      new Mesh(
        shape(
          [
            [0.84, 0],
            [0.7, 0.1],
          ],
          true,
        ),
        materials.dark,
      ),
    );
    const fan = new Mesh(new CircleGeometry(radius * 0.7, 32), materials.engine);
    fan.position.z = -0.1 * length;
    group.add(fan);
  }
  group.position.copy(at);
  return group;
}

/**
 * The engines' exhaust, which the merged mesh cannot hold, as it is added to what is behind it: a plume aft of each
 * nozzle, white-blue at its core and fading along it and to its edges, with bright shock diamonds near the nozzle.
 */
export function exhaust(): Group {
  const group = new Group();
  const material = new MeshBasicNodeMaterial({ transparent: true, blending: AdditiveBlending, depthWrite: false, side: DoubleSide });
  // A plume of radius 1 reaches 7 aft.
  const along = positionGeometry.z.div(-7);
  const facing = normalWorld.dot(cameraPosition.sub(positionWorld).normalize()).abs();
  const diamonds = along.mul(26).sin().abs().pow(12).mul(along.oneMinus().pow(3)).mul(2);
  const fade = along.oneMinus().pow(2.2).mul(facing.pow(2.5));
  material.colorNode = vec3(0.25, 0.55, 1)
    .add(vec3(0.6, 0.5, 0.2).mul(facing.pow(6)))
    .mul(fade.add(diamonds.mul(facing.pow(4))))
    .mul(2.2);
  const profile = Array.from({ length: 24 }, (_, i): [number, number] => {
    const t = i / 23;
    return [0.8 * (1 + 0.5 * Math.sin(t * Math.PI * 0.8)) * (1 - t) ** 0.6 + 0.001, -7 * t];
  });
  const plume = lathe(profile, 32);
  for (const [x, y, z, radius, length] of ENGINES) {
    const mesh = new Mesh(plume, material);
    mesh.position.set(x, y, z - length * 0.9);
    mesh.scale.setScalar(radius);
    group.add(mesh);
  }
  return group;
}
