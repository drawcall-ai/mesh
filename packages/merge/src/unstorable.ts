import { MeshPhysicalMaterial, TangentSpaceNormalMap, type Material, type MeshStandardMaterial, type Texture } from "three/webgpu";
import { mipmappedOf, samplerDataOf, transformOf } from "./textures.ts";

// Which materials a merged mesh stores as factors and textures: the rows of its material table, which it stores as glTF
// materials.

/** Maps a table material cannot hold. */
const UNSUPPORTED = ["envMap", "lightMap", "bumpMap", "displacementMap", "alphaMap", "specularIntensityMap", "specularColorMap"] as const;

/** The features of a physical material beyond a standard one's specular reflection, each off at 0. */
const PHYSICAL = ["clearcoat", "sheen", "iridescence", "anisotropy", "transmission", "dispersion", "diffuseRoughness", "retroreflectivity"] as const;

/**
 * Whether `material` is of the kind the table holds: a standard material, plain or as nodes, which carry the plain
 * one's flags, or a physical one whose only physical features are its index of refraction and specular intensity and
 * colour, as glTF's KHR_materials_ior and KHR_materials_specular give imported models.
 */
export function inTable(material: Material): material is MeshStandardMaterial {
  if (!("isMeshStandardMaterial" in material)) return false;
  if (!(material instanceof MeshPhysicalMaterial)) return true;
  return PHYSICAL.every((feature) => !material[feature]);
}

/**
 * Why `material` cannot be a table row, such as `material "brick" has bumpMap, which a stored standard material cannot
 * hold`, or null; one with no textures may still be kept as it is.
 */
export function unstorable(material: Material): string | null {
  const name = `material "${material.name || material.type}"`;
  if (!inTable(material)) {
    const features = material instanceof MeshPhysicalMaterial ? PHYSICAL.filter((feature) => material[feature]) : [];
    return features.length
      ? `${name} has the physical features ${features.join(", ")}, beyond a standard material's`
      : `${name} is a ${material.type}, not a standard material`;
  }
  const nodes = nodesOf(material);
  if (nodes.length) return `${name} sets ${nodes.join(", ")}, which a stored standard material cannot hold`;
  const unsupported = UNSUPPORTED.filter((key) => key in material && Reflect.get(material, key));
  if (unsupported.length) return `${name} has ${unsupported.join(", ")}, which a stored standard material cannot hold`;
  if (material.flatShading || material.wireframe || ("isNodeMaterial" in material && material.lights === false))
    return `${name} uses flat shading, wireframe or no lights, which a stored standard material cannot hold`;
  if (material.normalMap && material.normalMapType !== TangentSpaceNormalMap)
    return `${name} has an object-space normal map; only tangent-space ones are stored`;
  if (material.alphaHash || material.clippingPlanes?.length || material.stencilWrite)
    return `${name} uses alpha hashing, clipping planes or stencil writes, which a stored standard material cannot hold`;
  if (material.envMapIntensity !== 1)
    return `${name} has envMapIntensity ${material.envMapIntensity}, which a stored standard material cannot hold; leave it at 1`;
  const { map, normalMap, emissiveMap, aoMap, roughnessMap, metalnessMap } = material;
  for (const texture of [map, normalMap, emissiveMap, aoMap, roughnessMap, metalnessMap]) {
    if (!texture) continue;
    if ("isCubeTexture" in texture || "isDataArrayTexture" in texture || "isData3DTexture" in texture || "isCompressedArrayTexture" in texture)
      return `${name} has texture "${texture.name}", which is not a 2D texture`;
    if (texture.channel !== 0) return `${name} reads texture "${texture.name}" from uv channel ${texture.channel}; only the first is stored`;
  }
  // Occlusion from red, roughness from green and metalness from blue pack into one texture, as glTF packs them.
  const first = aoMap ?? roughnessMap ?? metalnessMap;
  if (first) {
    const sampling = (texture: Texture) => JSON.stringify([samplerDataOf(texture), mipmappedOf(texture)]);
    const [transform, sampled] = [transformOf(first), sampling(first)];
    const packs = (texture: Texture) => transformOf(texture).every((v, i) => Math.abs(v - transform[i]) <= 1e-6) && sampling(texture) === sampled;
    if ([aoMap, roughnessMap, metalnessMap].some((texture) => texture && !packs(texture)))
      return `${name} transforms or samples its occlusion, roughness and metalness maps differently, which do not pack into one texture`;
  }
  if (!plainJSON(material.userData)) return `${name} has userData that is not plain JSON, which is stored with it`;
  return null;
}

/** The nodes `material` sets, which no stored material holds. */
export function nodesOf(material: Material): string[] {
  return Object.entries(material).flatMap(([key, value]) => (key.endsWith("Node") && value != null ? [key] : []));
}

/** Whether JSON keeps `value` as it is, which `userData` must be to be stored. */
export function plainJSON(value: unknown): boolean {
  return (
    value === null ||
    typeof value === "string" ||
    typeof value === "boolean" ||
    (typeof value === "number" && Number.isFinite(value)) ||
    (Array.isArray(value) && value.every(plainJSON)) ||
    (typeof value === "object" && Object.getPrototypeOf(value) === Object.prototype && Object.values(value).every(plainJSON))
  );
}
