import { ReflectionProbe } from "@drawcall/mesh";
import { Box3, CylinderGeometry, Group, Mesh, PointLight, Shape, ShapeGeometry, SpotLight, Vector2, Vector3, type Material, type Object3D } from "three/webgpu";
import { ribs } from "./hull.ts";
import { CANOPY, NOSE, SIDES, UPPER, WARM, beam, box, deck, loft, materials, outline, point, shadowed, slab, type Station } from "./parts.ts";

// The starship's inside, its faces seen from inside: the bridge under the canopy at the nose, and a corridor running
// aft from it, each with its lamps, and its screens and strips, which glow and light it.

/** The corridor's section, its floor, chamfered walls and ceiling, counter-clockwise, in metres. */
const CORRIDOR: [number, number][] = [
  [0.8, 0],
  [1.25, 0.45],
  [1.25, 2.15],
  [0.8, 2.6],
  [-0.8, 2.6],
  [-1.25, 2.15],
  [-1.25, 0.45],
  [-0.8, 0],
  [0.8, 0],
];
/** Where the corridor ends aft; it opens into the bridge at z = 4. */
const AFT = -16;

/** The ship's inside, with its lamps, and to `merge` a reflection probe in the bridge and in the corridor. */
export function inside({ merge }: { merge: boolean }): Group {
  const ship = new Group().add(...bridge(), ...corridor());
  if (!merge) return shadowed(ship);
  // Each at eye height, between the lamps.
  const probes = [
    { box: new Box3(new Vector3(-5, 0, 4), new Vector3(5, 3.2, 15.5)), at: new Vector3(0, 1.6, 6.5) },
    { box: new Box3(new Vector3(-1.25, 0, AFT), new Vector3(1.25, 2.6, 4)), at: new Vector3(0, 1.5, -3.25) },
  ];
  for (const { box, at } of probes) {
    const probe = new ReflectionProbe(box);
    probe.position.copy(at);
    ship.add(probe);
  }
  return shadowed(ship);
}

/**
 * The bridge: its floor, the metal sides under the glass, the glass's inner face and frame, its back wall with the
 * corridor's door; a helm across the nose, a station along each side, the pilots' seats; warm coves along the
 * sides, a strip overhead and spots high on the back wall.
 */
function bridge(): Object3D[] {
  const floor = new Mesh(new ShapeGeometry(deck()).rotateX(-Math.PI / 2), materials.floor);
  const sides = SIDES.map((side) => new Mesh(loft(side, NOSE, { inward: true, scale: 0.99 }), materials.wall));
  const glass = new Mesh(loft(CANOPY, NOSE, { inward: true, scale: 0.99 }), materials.glass);
  const back = outline(UPPER, NOSE[0]);
  back.holes.push(new Shape([new Vector2(0.8, 0), new Vector2(0.8, 2.3), new Vector2(-0.8, 2.3), new Vector2(-0.8, 0)]));
  const wall = new Mesh(new ShapeGeometry(back), materials.wall);
  wall.position.z = NOSE[0][0];
  const parts: Object3D[] = [floor, ...sides, glass, wall, ribs(0.975, 0.1)];
  // A warm strip under the roof's ribs at the middle station, over the seats.
  parts.push(beam(point(CANOPY[2], NOSE[2], 0.95), point(CANOPY[3], NOSE[2], 0.95), 0.08, 0.03, materials.fixture));
  // Warm coves where the sides meet the glass.
  for (const corner of [CANOPY[0], CANOPY[CANOPY.length - 1]])
    for (let s = 0; s + 2 < NOSE.length; s++) parts.push(beam(point(corner, NOSE[s], 0.96), point(corner, NOSE[s + 1], 0.96), 0.06, 0.05, materials.fixture));
  // The door's frame and a strip over it; a walkway from it to the helm, edged with strips.
  parts.push(box([0.12, 2.42, 0.1], [-0.86, 1.21, 4.05], materials.frame), box([0.12, 2.42, 0.1], [0.86, 1.21, 4.05], materials.frame));
  parts.push(box([1.84, 0.12, 0.1], [0, 2.36, 4.05], materials.frame), box([1.4, 0.04, 0.04], [0, 2.5, 4.05], materials.strip));
  parts.push(box([1.6, 0.04, 6.4], [0, 0.02, 7.3], materials.panel));
  for (const x of [-0.82, 0.82]) parts.push(box([0.04, 0.03, 6.4], [x, 0.02, 7.3], materials.strip));
  // Panels on the back wall either side of the door, with a screen each.
  for (const side of [-1, 1]) {
    parts.push(box([2.2, 1.6, 0.06], [side * 2.3, 1.3, 4.03], materials.panel), box([1.4, 0.8, 0.03], [side * 2.3, 1.45, 4.08], materials.screen));
    parts.push(box([0.04, 0.03, 7], [side * 4.3, 0.02, 7.5], materials.amber));
  }
  // The helm across the nose, its screens on its sloping top.
  parts.push(desk(3.4, [0, 0, 10.6], 0, [materials.screen, materials.amber, materials.screen]));
  for (const side of [-1, 1]) {
    // A station along each side, facing in.
    parts.push(desk(2.6, [side * 3.75, 0, 7.4], (side * Math.PI) / 2, [materials.screen, materials.screen]));
    // A pilot's seat facing the helm.
    parts.push(...seat([side * 0.95, 0, 9]));
    // A warm spot high on the back wall, lighting the walkway and the seats.
    const spot = new SpotLight(WARM, 3, 0, 0.6, 0.7, 2);
    spot.position.set(side * 1.6, 2.9, 4.4);
    spot.target.position.set(side * 0.6, 0, 7.5);
    parts.push(spot, spot.target);
  }
  return parts;
}

/** A console `width` across at `at`, turned `turn` about the vertical, its user facing +z, a screen of each of `screens` on its sloping top. */
function desk(width: number, at: [number, number, number], turn: number, screens: Material[]): Group {
  const [depth, low, high] = [0.75, 0.85, 1.05];
  const body = new Mesh(
    slab(
      [
        [0, 0],
        [depth, 0],
        [depth, high],
        [0, low],
      ],
      width,
    ).rotateY(-Math.PI / 2),
    materials.console,
  );
  const tilt = Math.atan2(high - low, depth);
  const parts: Mesh[] = [body];
  screens.forEach((material, i) => {
    const screen = new Mesh(
      slab(
        [
          [0, 0],
          [depth * 0.8, 0],
          [depth * 0.8, 0.02],
          [0, 0.02],
        ],
        width / screens.length - 0.1,
      ).rotateY(-Math.PI / 2),
      material,
    );
    screen.rotation.x = -tilt;
    screen.position.set((i - (screens.length - 1) / 2) * (width / screens.length), low + 0.01, depth * 0.1);
    parts.push(screen);
  });
  const group = new Group().add(...parts);
  group.position.set(...at);
  group.rotation.y = turn;
  return group;
}

/** A seat at `at`, facing +z, on a pedestal. */
function seat([x, y, z]: [number, number, number]): Mesh[] {
  const pedestal = new Mesh(new CylinderGeometry(0.08, 0.22, 0.42, 16), materials.frame);
  pedestal.position.set(x, y + 0.21, z);
  const back = box([0.56, 0.8, 0.1], [x, y + 0.95, z - 0.3], materials.seat);
  const head = box([0.34, 0.22, 0.1], [x, y + 1.5, z - 0.37], materials.seat);
  const arms = [-1, 1].map((side) => box([0.07, 0.07, 0.5], [x + side * 0.33, y + 0.72, z - 0.02], materials.frame));
  for (const part of [back, head]) part.rotation.x = -0.15;
  return [pedestal, box([0.6, 0.14, 0.6], [x, y + 0.48, z], materials.seat), back, head, ...arms];
}

/**
 * The corridor aft of the bridge: chamfered walls, framed every 2.5 m, a warm ceiling lamp between each two frames, and
 * cyan strips along its floor and walls; a door closes it aft.
 */
function corridor(): Object3D[] {
  // Its walls in panels, the chamfers along the floor and the ceiling darker than the walls.
  const length: Station[] = [
    [AFT, 1, 1],
    [4, 1, 1],
  ];
  const finish = [materials.panel, materials.wall, materials.wall, materials.panel, materials.wall, materials.wall, materials.panel, materials.floor];
  const parts: Object3D[] = finish.map((material, i) => new Mesh(loft(CORRIDOR.slice(i, i + 2), length, { inward: true }), material));
  const end = new Mesh(new ShapeGeometry(outline(CORRIDOR, [AFT, 1, 1])), materials.panel);
  end.position.z = AFT;
  parts.push(end, box([1.2, 2.2, 0.06], [0, 1.1, AFT + 0.03], materials.console), box([1.3, 0.04, 0.04], [0, 2.3, AFT + 0.06], materials.strip));
  for (let z = AFT + 1.25; z < 4; z += 2.5) {
    const stations: Station[] = [
      [z - 0.15, 1, 1],
      [z - 0.15, 0.92, 0.94],
      [z + 0.15, 0.92, 0.94],
      [z + 0.15, 1, 1],
    ];
    parts.push(new Mesh(loft(CORRIDOR.slice(0, 8), stations, { inward: true }), materials.frame));
  }
  for (const side of [-1, 1]) {
    parts.push(box([0.03, 0.04, 4 - AFT], [side * 1.235, 1.05, (4 + AFT) / 2], materials.strip));
    parts.push(box([0.04, 0.03, 4 - AFT], [side * 0.76, 0.015, (4 + AFT) / 2], materials.strip));
  }
  // Doors to the cabins either side, each with its lock's amber light.
  for (const [side, z] of [
    [-1, -8.75],
    [1, -3.75],
    [-1, 1.25],
  ]) {
    parts.push(box([0.06, 1.6, 1.1], [side * 1.22, 1.3, z], materials.console));
    parts.push(box([0.04, 0.12, 0.08], [side * 1.19, 1.5, z + 0.7], materials.amber));
  }
  for (let z = AFT + 2.5; z < 3; z += 2.5) {
    parts.push(box([0.9, 0.03, 0.4], [0, 2.585, z], materials.fixture));
    const lamp = new PointLight(WARM, 0.5, 0, 2);
    lamp.position.set(0, 2.45, z);
    parts.push(lamp);
  }
  return parts;
}
