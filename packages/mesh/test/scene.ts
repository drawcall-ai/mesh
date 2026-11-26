import {
  BoxGeometry,
  DataTexture,
  DoubleSide,
  Group,
  InstancedMesh,
  Matrix4,
  Mesh,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  NoColorSpace,
  PlaneGeometry,
  RepeatWrapping,
  SRGBColorSpace,
  SphereGeometry,
} from "three/webgpu";

/** A `size`² texture of two colours in squares of `cell` texels. */
export function checker(size: number, cell: number, a: number[], b: number[], srgb: boolean): DataTexture {
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) data.set(((x / cell) ^ (y / cell)) & 1 ? a : b, (y * size + x) * 4);
  const texture = new DataTexture(data, size, size);
  texture.colorSpace = srgb ? SRGBColorSpace : NoColorSpace;
  texture.wrapS = texture.wrapT = RepeatWrapping;
  texture.needsUpdate = true;
  return texture;
}

/**
 * A small static scene of what merges: textured boxes of different texture sizes, one map tiled, one non-square; a
 * double-sided plane; vertex colours; instances; a plain material; a transparent physical one, which stays as it is;
 * and a hidden mesh, which goes.
 */
export function scene(): Group {
  const group = new Group();
  const brick = new MeshStandardMaterial({
    name: "brick",
    map: checker(64, 8, [200, 80, 60, 255], [120, 40, 30, 255], true),
    roughnessMap: checker(32, 4, [0, 200, 0, 255], [0, 60, 0, 255], false),
    roughness: 0.9,
    metalness: 0.1,
  });
  brick.map?.repeat.set(2, 2);
  const tiles = new MeshStandardMaterial({ name: "tiles", map: checker(16, 2, [40, 90, 200, 255], [230, 230, 230, 255], true), userData: { weather: 0.5 } });
  const box = new Mesh(new BoxGeometry(1, 1, 1), brick);
  box.position.set(-1.2, 0.5, 0);
  box.rotation.y = 0.4;
  const other = new Mesh(new BoxGeometry(0.8, 0.8, 0.8), tiles);
  other.position.set(0.2, 0.4, 0.4);
  other.castShadow = true;
  const plane = new Mesh(new PlaneGeometry(1, 1), new MeshStandardMaterial({ name: "leaf", color: "#3a7d2c", side: DoubleSide }));
  plane.position.set(1.4, 0.6, -0.2);
  plane.rotation.y = 1.1;
  const colored = new BoxGeometry(0.4, 0.4, 0.4);
  colored.setAttribute("color", colored.getAttribute("position").clone());
  for (let i = 0; i < colored.getAttribute("color").count; i++) colored.getAttribute("color").setXYZ(i, Math.random(), 0.5, 0.5);
  const tinted = new Mesh(colored, new MeshStandardMaterial({ name: "tinted", vertexColors: true }));
  tinted.position.set(0, 1.3, -0.6);
  const balls = new InstancedMesh(
    new SphereGeometry(0.15, 12, 8),
    new MeshStandardMaterial({ name: "metal", color: "#cccccc", metalness: 1, roughness: 0.3 }),
    3,
  );
  for (let i = 0; i < 3; i++) balls.setMatrixAt(i, new Matrix4().makeTranslation(-0.6 + i * 0.6, 0.15, 1));
  const glass = new Mesh(
    new BoxGeometry(0.5, 0.5, 0.5),
    new MeshPhysicalMaterial({ name: "glass", color: "#88aacc", transparent: true, opacity: 0.4, roughness: 0.05 }),
  );
  glass.position.set(1, 0.25, 0.9);
  const hidden = new Mesh(new BoxGeometry(), brick);
  hidden.visible = false;
  group.add(box, other, plane, tinted, balls, glass, hidden);
  return group;
}

/** The cache plugin tags each function a load passes inline with its identity; tests stand in for it. */
export const inline = <T extends object>(fn: T, id: string): T => Object.assign(fn, { [Symbol.for("@drawcall/cache.function")]: id });
