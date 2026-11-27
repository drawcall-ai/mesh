// How baked values from 0 to 1 are written to bytes: on curves that give dim values more of a byte's steps, where the
// eye tells them apart most and an interior's light and AO mostly lie.

/** AO on a square-root curve, which the shader squares back: an interior's AO of 0.01 takes 25 steps rather than 2. */
export const sqrtEncoded = (ao: number): number => Math.sqrt(ao);

/** Linear light sRGB-encoded, as the GPU decodes an sRGB texture. */
export const srgbEncoded = (linear: number): number => (linear <= 0.0031308 ? linear * 12.92 : 1.055 * linear ** (1 / 2.4) - 0.055);

/** sRGB-encoded light back to linear. */
export const srgbDecoded = (encoded: number): number => (encoded <= 0.04045 ? encoded / 12.92 : ((encoded + 0.055) / 1.055) ** 2.4);

/** `value`, at least 0, as `encode` writes it to a byte, encoded values past 1 clipped. */
export const byteOf = (value: number, encode: (value: number) => number): number => Math.round(Math.min(1, encode(Math.max(0, value))) * 255);
