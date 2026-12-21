import assert from "node:assert/strict";
import test from "node:test";
import {
  DEFAULT_VIDEO_EDIT_MODELS,
  resolveMediaAssetUrl,
  resolveOutputDimensions,
  resolutionsForMode,
  vsrScaleFactor,
} from "./videoEditConfig.ts";

test("try-on and swap each define their single default model", () => {
  assert.equal(DEFAULT_VIDEO_EDIT_MODELS.tryon.length, 1);
  assert.equal(DEFAULT_VIDEO_EDIT_MODELS.tryon[0].id, "wearact-480p");
  assert.equal(DEFAULT_VIDEO_EDIT_MODELS.swap.length, 1);
  assert.equal(DEFAULT_VIDEO_EDIT_MODELS.swap[0].id, "loxi-edit-fp8");
});

test("output dimensions scale cleanly with VSR factor", () => {
  assert.equal(vsrScaleFactor("off"), 1);
  assert.equal(vsrScaleFactor("nanovsr-2x"), 2);
  assert.equal(vsrScaleFactor("nanovsr-4x"), 4);

  const tryonNative = resolveOutputDimensions("tryon", "480x832", "off");
  assert.deepEqual(tryonNative, {
    baseWidth: 480,
    baseHeight: 832,
    outputWidth: 480,
    outputHeight: 832,
    scale: 1,
  });

  const tryon2x = resolveOutputDimensions("tryon", "480x832", "nanovsr-2x");
  assert.deepEqual(tryon2x, {
    baseWidth: 480,
    baseHeight: 832,
    outputWidth: 960,
    outputHeight: 1664,
    scale: 2,
  });

  const swap4x = resolveOutputDimensions("swap", "384x672", "nanovsr-4x");
  assert.deepEqual(swap4x, {
    baseWidth: 384,
    baseHeight: 672,
    outputWidth: 1536,
    outputHeight: 2688,
    scale: 4,
  });

  const fallback = resolveOutputDimensions("swap", "unknown-key", "off");
  assert.equal(fallback.baseWidth, resolutionsForMode("swap")[0].width);
  assert.equal(fallback.baseHeight, resolutionsForMode("swap")[0].height);
});

test("resolveMediaAssetUrl preserves blob/http URLs and prefixes relative backend paths", () => {
  assert.equal(resolveMediaAssetUrl("http://127.0.0.1:8894", "blob:http://localhost/abc"), "blob:http://localhost/abc");
  assert.equal(resolveMediaAssetUrl("http://127.0.0.1:8894/", "/api/tryon/asset/p1/input.mp4"), "http://127.0.0.1:8894/api/tryon/asset/p1/input.mp4");
  assert.equal(resolveMediaAssetUrl("", "/api/swap/job/1/out.mp4"), "/api/swap/job/1/out.mp4");
});
