import {
  BoxGeometry,
  CompressedTexture,
  DataTexture,
  DoubleSide,
  Group,
  InstancedMesh,
  LinearMipmapLinearFilter,
  Matrix4,
  Mesh,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  NoColorSpace,
  PlaneGeometry,
  RGBA_S3TC_DXT1_Format,
  RGFormat,
  RepeatWrapping,
  SRGBColorSpace,
  SphereGeometry,
} from "three/webgpu";

/** A `size`×`height` texture of two colours in squares of `cell` texels. */
export function checker(size: number, cell: number, a: number[], b: number[], srgb: boolean, height = size): DataTexture {
  const data = new Uint8Array(size * height * 4);
  for (let y = 0; y < height; y++) for (let x = 0; x < size; x++) data.set(((x / cell) ^ (y / cell)) & 1 ? a : b, (y * size + x) * 4);
  const texture = new DataTexture(data, size, height);
  texture.colorSpace = srgb ? SRGBColorSpace : NoColorSpace;
  texture.wrapS = texture.wrapT = RepeatWrapping;
  texture.needsUpdate = true;
  return texture;
}

/**
 * A `size`² normal map of two channels, as BC5 files are, which three rebuilds z for: tilted both ways in squares of
 * `cell` texels.
 */
function rgNormals(size: number, cell: number): DataTexture {
  const data = new Uint8Array(size * size * 2);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) data.set(((x / cell) ^ (y / cell)) & 1 ? [230, 200] : [26, 56], (y * size + x) * 2);
  const texture = new DataTexture(data, size, size, RGFormat);
  texture.wrapS = texture.wrapT = RepeatWrapping;
  texture.needsUpdate = true;
  return texture;
}

/** A `size`² BC1 texture of one mip level, in stripes a texel wide of two colours of 5:6:5 bits. */
function compressedStripes(size: number, a565: number, b565: number): CompressedTexture {
  const data = new Uint8Array((size / 4) ** 2 * 8);
  // Colour 0 above colour 1 keeps four colours; indices 0 and 1 alternate along each row.
  for (let block = 0; block < data.length; block += 8) data.set([a565 & 0xff, a565 >> 8, b565 & 0xff, b565 >> 8, 0x44, 0x44, 0x44, 0x44], block);
  const texture = new CompressedTexture([{ data, width: size, height: size }], size, size, RGBA_S3TC_DXT1_Format);
  texture.colorSpace = SRGBColorSpace;
  texture.wrapS = texture.wrapT = RepeatWrapping;
  texture.minFilter = LinearMipmapLinearFilter;
  texture.needsUpdate = true;
  return texture;
}

/**
 * A small static scene of what merges: textured boxes of different texture sizes, one map not square, one tiled and
 * turned, one normal-mapped in two channels and physical with only a specular reflection of its own, one of two
 * materials by groups within a draw range; a mirrored sphere with tangents of its own and every map but a base colour
 * map, in a hierarchy in centimetres; a double-sided leaf cut out by alpha testing and normal-mapped, with tangents and
 * without; vertex colours; instances; a transparent standard material; a ground that receives the shadows the others
 * cast, and a slab that does not; a transparent physical material with a clear coat, which stays as it is; and a
 * hidden mesh, which goes.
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
  if (brick.map) {
    brick.map.repeat.set(2, 2);
    brick.map.rotation = 0.4;
    // Drawn smaller than its texels, through every mip level.
    brick.map.minFilter = LinearMipmapLinearFilter;
    brick.map.generateMipmaps = true;
  }
  // Physical with only the specular reflection of glTF's KHR_materials_ior and KHR_materials_specular, as models
  // exported from Blender are.
  const tiles = new MeshPhysicalMaterial({
    name: "tiles",
    map: checker(16, 2, [40, 90, 200, 255], [230, 230, 230, 255], true),
    normalMap: rgNormals(16, 4),
    ior: 1.45,
    specularColor: "#b4b4b4",
    specularIntensity: 0.6,
    userData: { weather: 0.5 },
  });
  const box = new Mesh(new BoxGeometry(1, 1, 1), brick);
  box.position.set(-1.2, 0.5, 0);
  box.rotation.y = 0.4;
  const other = new Mesh(new BoxGeometry(0.8, 0.8, 0.8), tiles);
  other.position.set(0.2, 0.4, 0.4);
  const leafMap = checker(16, 4, [255, 255, 255, 255], [255, 255, 255, 0], true);
  // Veins tilted both ways on both axes, on the back side, which faces the camera.
  const veins = checker(16, 8, [230, 230, 200, 255], [26, 26, 200, 255], false);
  const plane = new Mesh(
    new PlaneGeometry(1, 1),
    new MeshStandardMaterial({ name: "leaf", color: "#d8f0c0", side: DoubleSide, map: leafMap, alphaTest: 0.5, normalMap: veins }),
  );
  plane.position.set(1.4, 0.6, -0.2);
  plane.rotation.y = 1.1 + Math.PI;
  // The same leaf with tangents of its own, as glTF models often have, which three lights its normal map with.
  const tangentLeaf = plane.clone();
  tangentLeaf.geometry = plane.geometry.clone();
  tangentLeaf.geometry.computeTangents();
  tangentLeaf.position.set(-0.9, 0.6, 1.2);
  const colored = new BoxGeometry(0.4, 0.4, 0.4);
  const position = colored.getAttribute("position");
  colored.setAttribute("color", position.clone());
  for (let i = 0; i < position.count; i++) colored.getAttribute("color").setXYZ(i, position.getX(i) + 0.5, 0.5, position.getZ(i) + 0.5);
  // A compressed map of one level, as a KTX2 file may be, which three reads that level of alone.
  const stripes8 = compressedStripes(64, 0xffe0, 0x0010);
  stripes8.repeat.set(4, 4);
  const tinted = new Mesh(colored, new MeshStandardMaterial({ name: "tinted", vertexColors: true, map: stripes8 }));
  tinted.position.set(-0.3, 0.9, 1.5);
  const balls = new InstancedMesh(
    new SphereGeometry(0.15, 12, 8),
    new MeshStandardMaterial({
      name: "metal",
      color: "#cccccc",
      metalness: 1,
      roughness: 0.3,
      map: checker(2, 1, [255, 255, 255, 255], [180, 180, 180, 255], true),
    }),
    3,
  );
  for (let i = 0; i < 3; i++) balls.setMatrixAt(i, new Matrix4().makeTranslation(-0.6 + i * 0.6, 0.15, 1));
  const glass = new Mesh(
    new BoxGeometry(0.5, 0.5, 0.5),
    new MeshPhysicalMaterial({ name: "glass", color: "#88aacc", transparent: true, opacity: 0.4, roughness: 0.05, clearcoat: 1 }),
  );
  glass.position.set(1, 0.25, 0.9);
  // Every map a table holds but a base colour map, each of high contrast: normals tilted both ways, rough and smooth,
  // metal and not, occluded and open, glowing and dark.
  // A sphere, so that the sun's highlight, which roughness spreads, lands on it.
  const panel = new Mesh(
    new SphereGeometry(0.5, 32, 16),
    new MeshStandardMaterial({
      name: "panel",
      color: "#c8b28a",
      normalMap: checker(32, 8, [250, 250, 180, 255], [6, 6, 180, 255], false),
      roughnessMap: checker(32, 8, [0, 100, 0, 255], [0, 255, 0, 255], false),
      metalnessMap: checker(32, 16, [0, 0, 255, 255], [0, 0, 0, 255], false),
      aoMap: checker(32, 8, [0, 0, 0, 255], [255, 0, 0, 255], false),
      emissiveMap: checker(32, 4, [255, 120, 0, 255], [0, 0, 0, 255], true),
      emissive: "#ffffff",
      emissiveIntensity: 0.6,
      metalness: 1,
    }),
  );
  // Tangents of its own, as glTF models often have, which three lights its normal map with; mirrored, as a model may
  // be; in a model in centimetres, scaled to metres by its root, as imported hierarchies often are.
  panel.geometry.computeTangents();
  panel.position.set(60, 50, -100);
  panel.scale.set(-100, 100, 100);
  const centimetres = new Group().add(panel);
  centimetres.scale.setScalar(0.01);
  // A box of frosted glass, a transparent standard material, which draws apart from the opaque ones.
  const frost = new Mesh(new BoxGeometry(0.5, 0.5, 0.5), new MeshStandardMaterial({ name: "frost", color: "#d04040", transparent: true, opacity: 0.5 }));
  frost.position.set(-0.9, 0.25, 0.4);
  // A slab in the tiles box's shadow that receives none, checkered on a map four times as wide as it is high and
  // without mip levels, which a mipmapped filter then does not read.
  const flatStripes = checker(64, 8, [240, 220, 160, 255], [60, 50, 40, 255], true, 16);
  flatStripes.repeat.set(4, 4);
  flatStripes.minFilter = LinearMipmapLinearFilter;
  const slab = new Mesh(new BoxGeometry(0.6, 0.04, 0.6), new MeshStandardMaterial({ name: "slab", map: flatStripes }));
  slab.position.set(1.0, 0.02, 0.3);
  // A box of two materials by its faces' groups, drawn from the middle of its first face to the middle of its last, as a
  // model's mesh may be.
  const sides = new BoxGeometry(0.3, 0.3, 0.3);
  sides.setDrawRange(3, 30);
  const patched = new Mesh(sides, [brick, brick, tiles, brick, tiles, brick]);
  patched.position.set(0.4, 0.15, 1.6);
  // Stripes a texel wide, tiled, which the ground's far side reads from its smallest mip levels, as their averages.
  const stripes = checker(64, 1, [240, 220, 160, 255], [60, 50, 40, 255], true);
  stripes.repeat.set(8, 8);
  stripes.minFilter = LinearMipmapLinearFilter;
  stripes.generateMipmaps = true;
  const ground = new Mesh(new PlaneGeometry(5, 5).rotateX(-Math.PI / 2), new MeshStandardMaterial({ name: "ground", color: "#ffffff", map: stripes }));
  ground.receiveShadow = true;
  for (const caster of [box, other, plane, tangentLeaf, balls, panel, patched]) caster.castShadow = true;
  const hidden = new Mesh(new BoxGeometry(), brick);
  hidden.visible = false;
  group.add(box, other, plane, tangentLeaf, tinted, balls, centimetres, frost, slab, ground, glass, patched, hidden);
  return group;
}
