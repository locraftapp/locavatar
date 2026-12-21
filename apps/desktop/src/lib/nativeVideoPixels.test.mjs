import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { stripTypeScriptTypes } from "node:module";
import { runInNewContext } from "node:vm";
import { OpaqueRgbPixels } from "./nativeVideoPixels.ts";

function expected(src) {
  const rgba = new Uint8ClampedArray(src.length / 3 * 4);
  for (let i = 0, j = 0; i < src.length; i += 3, j += 4) {
    rgba[j] = src[i];
    rgba[j + 1] = src[i + 1];
    rgba[j + 2] = src[i + 2];
    rgba[j + 3] = 255;
  }
  return rgba;
}

test("interleaved bytes and opaque alpha match the 2d paint path over reused frames", () => {
  // Websocket RGB starts 17 bytes into every binary packet.
  const rgb = new Uint8Array(17 + 576 * 1024 * 3).subarray(17);
  const rgba = new Uint8ClampedArray(576 * 1024 * 4);
  const pixels = new OpaqueRgbPixels(rgba);
  for (const frame of [0, 37]) {
    for (let i = 0; i < rgb.length; i++) {
      rgb[i] = (Math.imul(i >>> 10, 1259) ^ (i + frame)) & 255;
    }
    pixels.write(rgb);
    assert.deepEqual(rgba, expected(rgb));
  }
});

test("an unaligned destination falls back without leaking into adjacent bytes", () => {
  const storage = new Uint8ClampedArray(10).fill(42);
  const rgba = storage.subarray(1, 9);
  const pixels = new OpaqueRgbPixels(rgba);
  pixels.write(Uint8Array.of(0x10, 0x80, 0xff, 7, 4, 1));
  assert.deepEqual([...storage], [42, 0x10, 0x80, 0xff, 255, 7, 4, 1, 255, 42]);
});

test("resizing replaces the buffer and malformed sizes never write partial pixels", () => {
  const small = new Uint8ClampedArray(4);
  const large = new Uint8ClampedArray(8);
  const first = new OpaqueRgbPixels(small);
  const next = new OpaqueRgbPixels(large);
  assert.equal(first.write(Uint8Array.of(1, 18, 37)), true);
  assert.equal(next.write(Uint8Array.of(2, 3, 4, 255, 0, 0)), true);
  assert.equal(next.write(Uint8Array.of(5, 6, 7)), false);
  assert.equal(next.write(Uint8Array.of(5, 6, 7, 8, 9, 10, 11)), false);
  assert.deepEqual([...small], [1, 18, 37, 255]);
  assert.deepEqual([...large], [2, 3, 4, 255, 255, 0, 0, 255]);
});

test("big-endian hosts use byte writes even for aligned ImageData", () => {
  const module = readFileSync(new URL("./nativeVideoPixels.ts", import.meta.url), "utf8");
  const script = stripTypeScriptTypes(module).replace("export class", "class") + "\nOpaqueRgbPixels;";
  class SimulatedBigEndianUint32Array {
    static of() { return {buffer: Uint8Array.of(0, 0, 0, 1).buffer}; }
    constructor() { assert.fail("native-endian word writes would reverse the channel order"); }
  }
  const Pixels = runInNewContext(script, {Uint8Array, Uint32Array: SimulatedBigEndianUint32Array});
  const rgba = new Uint8ClampedArray(8);
  assert.equal(new Pixels(rgba).write(Uint8Array.of(65, 95, 203, 255, 1, 0)), true);
  assert.deepEqual([...rgba], [65, 95, 203, 255, 255, 1, 0, 255]);
});
