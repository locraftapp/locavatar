const LITTLE_ENDIAN = new Uint8Array(Uint32Array.of(1).buffer)[0] === 1;

/** Convert wire RGB to opaque Canvas ImageData without changing any colour. */
export class OpaqueRgbPixels {
  private readonly rgba: Uint8ClampedArray;
  private readonly words: Uint32Array | null;

  constructor(rgba: Uint8ClampedArray) {
    this.rgba = rgba;
    this.words = LITTLE_ENDIAN && rgba.byteOffset % 4 === 0 && rgba.byteLength % 4 === 0
      ? new Uint32Array(rgba.buffer, rgba.byteOffset, rgba.byteLength / 4)
      : null;
  }

  write(rgb: Uint8Array): boolean {
    if (rgb.length % 3 || rgb.length * 4 !== this.rgba.length * 3) return false;
    const words = this.words;
    if (words) {
      // One aligned write per pixel. The RGB source need not be aligned.
      for (let i = 0, j = 0; i < rgb.length; i += 3, j++) {
        words[j] = 0xff000000 | rgb[i] | (rgb[i + 1] << 8) | (rgb[i + 2] << 16);
      }
    } else {
      const rgba = this.rgba;
      for (let i = 0, j = 0; i < rgb.length; i += 3, j += 4) {
        rgba[j] = rgb[i];
        rgba[j + 1] = rgb[i + 1];
        rgba[j + 2] = rgb[i + 2];
        rgba[j + 3] = 255;
      }
    }
    return true;
  }
}
