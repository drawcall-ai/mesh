import * as THREE from "three/webgpu";
import { mergeGeometries, mergeVertices } from "three/addons/utils/BufferGeometryUtils.js";

/** A box with UVs in metres on every face, so tiling textures keep their real-world scale. */
export function box(w: number, h: number, d: number): THREE.BufferGeometry {
  const g = new THREE.BoxGeometry(w, h, d);
  const uv = g.getAttribute("uv");
  // BoxGeometry faces in order ±x, ±y, ±z, four vertices each; [u span, v span] per face
  const spans: [number, number][] = [
    [d, h],
    [d, h],
    [w, d],
    [w, d],
    [w, h],
    [w, h],
  ];
  spans.forEach(([su, sv], face) => {
    for (let i = face * 4; i < face * 4 + 4; i++) uv.setXY(i, uv.getX(i) * su, uv.getY(i) * sv);
  });
  return g;
}

/** A translation followed by rotations about x, then y (radians). */
export function pose(x: number, y: number, z: number, ry = 0, rx = 0): THREE.Matrix4 {
  const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, ry, 0, "YXZ"));
  return new THREE.Matrix4().compose(new THREE.Vector3(x, y, z), q, new THREE.Vector3(1, 1, 1));
}

/** Merges geometries that share attributes; non-indexed inputs get an index first. */
export function merge(list: THREE.BufferGeometry[]): THREE.BufferGeometry {
  const parts = list.map((g) => (g.index ? strip(g) : mergeVertices(strip(g))));
  const merged = mergeGeometries(parts);
  if (!merged) throw new Error("mergeGeometries failed: inputs have different attributes");
  return merged;
}

/** Keeps only the attributes all generators share, so any two parts can merge. */
function strip(g: THREE.BufferGeometry): THREE.BufferGeometry {
  for (const name of Object.keys(g.attributes)) if (!["position", "normal", "uv", "color"].includes(name)) g.deleteAttribute(name);
  g.morphAttributes = {};
  g.clearGroups();
  return g;
}

/** Adds a constant vertex colour so the geometry can merge with vertex-coloured parts. */
export function tint(g: THREE.BufferGeometry, color: THREE.Color): THREE.BufferGeometry {
  const n = g.getAttribute("position").count;
  const data = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) color.toArray(data, i * 3);
  g.setAttribute("color", new THREE.BufferAttribute(data, 3));
  return g;
}

/**
 * Collects geometry per material and builds one shadowed mesh per material. `at(matrix)`
 * returns a view that places everything added through it in a local frame.
 */
export class Parts {
  constructor(
    private readonly byMaterial = new Map<THREE.Material, THREE.BufferGeometry[]>(),
    private readonly matrix?: THREE.Matrix4,
    /** Faces seen from inside, by material, apart from the rest, for parts placed in a wall. */
    private readonly insideByMaterial = new Map<THREE.Material, THREE.BufferGeometry[]>(),
    /** The thickness of the wall these parts are placed in, its outer face at z = 0 facing +z, if they are. */
    private readonly wall?: number,
  ) {}

  /** These parts placed by `matrix`, in a wall `wall` thick if given, whose faces seen from inside go apart. */
  at(matrix: THREE.Matrix4, wall = this.wall): Parts {
    return new Parts(this.byMaterial, this.matrix ? this.matrix.clone().multiply(matrix) : matrix, this.insideByMaterial, wall);
  }

  add(material: THREE.Material, ...geometries: THREE.BufferGeometry[]): void {
    const { wall } = this;
    for (const g of geometries) {
      // In a wall, faces that face in, such as the glass's inner face, and those in its inner half that do not face
      // out are seen from inside: the room sides of frames, sills and reveals.
      const sides = wall === undefined ? [g, null] : seenFrom(g, (centre, normal) => normal.z < -0.5 || (centre.z < -wall / 2 && normal.z < 0.5));
      sides.forEach((side, inside) => {
        if (!side) return;
        const byMaterial = inside ? this.insideByMaterial : this.byMaterial;
        byMaterial.set(material, [...(byMaterial.get(material) ?? []), this.matrix ? side.applyMatrix4(this.matrix) : side]);
      });
    }
  }

  /** Adds geometries seen from outside, whichever wall these parts are placed in. */
  addOutside(material: THREE.Material, ...geometries: THREE.BufferGeometry[]): void {
    const list = this.byMaterial.get(material) ?? [];
    this.byMaterial.set(material, [...list, ...geometries.map((g) => (this.matrix ? g.applyMatrix4(this.matrix) : g))]);
  }

  /** A mesh per material of the faces seen from outside, or of those seen from `inside`. */
  build(name: string, inside = false): THREE.Group {
    const group = new THREE.Group();
    group.name = name;
    for (const [material, list] of inside ? this.insideByMaterial : this.byMaterial) {
      const mesh = new THREE.Mesh(merge(list), material);
      mesh.name = `${name}:${material.name}`;
      mesh.castShadow = mesh.receiveShadow = true;
      group.add(mesh);
    }
    return group;
  }
}

/**
 * `g`'s triangles seen from outside, then those seen from inside, as `inside` tells by each one's centre and normal,
 * each as a geometry of the vertices it uses, or null for none.
 */
function seenFrom(g: THREE.BufferGeometry, inside: (centre: THREE.Vector3, normal: THREE.Vector3) => boolean): (THREE.BufferGeometry | null)[] {
  const position = g.getAttribute("position");
  const index = g.index?.array ?? Array.from({ length: position.count }, (_, v) => v);
  const kept: number[][] = [[], []];
  const [a, b, c, centre, normal] = [0, 0, 0, 0, 0].map(() => new THREE.Vector3());
  for (let t = 0; t < index.length; t += 3) {
    a.fromBufferAttribute(position, index[t]);
    b.fromBufferAttribute(position, index[t + 1]);
    c.fromBufferAttribute(position, index[t + 2]);
    centre.copy(a).add(b).add(c).divideScalar(3);
    normal.subVectors(b, a).cross(c.clone().sub(a)).normalize();
    kept[inside(centre, normal) ? 1 : 0].push(index[t], index[t + 1], index[t + 2]);
  }
  return kept.map((triangles) => {
    if (!triangles.length) return null;
    if (triangles.length === index.length) return g;
    const part = g.clone();
    part.setIndex(triangles);
    return part;
  });
}

/** Appends vertices and triangles by hand for surfaces no three.js geometry produces. */
export class MeshBuilder {
  private readonly position: number[] = [];
  private readonly uv: number[] = [];
  private readonly color: number[] = [];
  private readonly index: number[] = [];

  get count(): number {
    return this.position.length / 3;
  }

  vertex(p: THREE.Vector3, u: number, v: number, c: THREE.Color): number {
    this.position.push(p.x, p.y, p.z);
    this.uv.push(u, v);
    this.color.push(c.r, c.g, c.b);
    return this.count - 1;
  }

  /** Two triangles over a, b, c, d in counter-clockwise order seen from the front. */
  quad(a: number, b: number, c: number, d: number): void {
    this.index.push(a, b, c, a, c, d);
  }

  triangle(a: number, b: number, c: number): void {
    this.index.push(a, b, c);
  }

  /** Vertex normals are averaged only over shared vertices, so separate pieces stay separate. */
  geometry(): THREE.BufferGeometry {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(this.position, 3));
    g.setAttribute("uv", new THREE.Float32BufferAttribute(this.uv, 2));
    g.setAttribute("color", new THREE.Float32BufferAttribute(this.color, 3));
    g.setIndex(this.index);
    g.computeVertexNormals();
    return g;
  }
}

/** A polyline with its corners rounded by quadratic arcs, for tubes such as downpipes. */
export function roundedPath(points: THREE.Vector3[], radius: number): THREE.CurvePath<THREE.Vector3> {
  const path = new THREE.CurvePath<THREE.Vector3>();
  let from = points[0]?.clone();
  if (!from) throw new Error("roundedPath needs points");
  for (let i = 1; i < points.length; i++) {
    const corner = points[i];
    if (!corner) break;
    const next = points[i + 1];
    if (!next) {
      path.add(new THREE.LineCurve3(from, corner));
      break;
    }
    const inLen = corner.distanceTo(from);
    const outLen = corner.distanceTo(next);
    const r = Math.min(radius, inLen / 2, outLen / 2);
    const a = corner.clone().addScaledVector(from.clone().sub(corner).normalize(), r);
    const b = corner.clone().addScaledVector(next.clone().sub(corner).normalize(), r);
    path.add(new THREE.LineCurve3(from, a));
    path.add(new THREE.QuadraticBezierCurve3(a, corner.clone(), b));
    from = b;
  }
  return path;
}
