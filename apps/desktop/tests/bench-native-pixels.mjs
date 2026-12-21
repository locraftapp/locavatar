// Manual Windows CPU comparison; isolated headless Edge, no model or dependencies.
// From apps/desktop: node tests/bench-native-pixels.mjs
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtemp, writeFile, rm, readFile } from "node:fs/promises";
import { stripTypeScriptTypes } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

function bench(OpaqueRgbPixels) {
  // Renderer from 421d80c; both arms reuse ImageData and the same 2-D context.
  function byteRenderer(rgb, image) {
    const dst = image.data;
    for (let i = 0, j = 0; i < rgb.length; i += 3, j += 4) {
      dst[j] = rgb[i];
      dst[j + 1] = rgb[i + 1];
      dst[j + 2] = rgb[i + 2];
      dst[j + 3] = 255;
    }
  }

  function measure(width, height, frames) {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    const oldImage = ctx.createImageData(width, height);
    const newImage = ctx.createImageData(width, height);
    const pixels = new OpaqueRgbPixels(newImage.data);
    const rgb = new Uint8Array(width * height * 3 + 17).subarray(17);
    let rand = 1153;
    for (let i = 0; i < rgb.length; i++) {
      rand = (Math.imul(rand, 1103515245) + 12345) >>> 0;
      rgb[i] = (rand >>> 11) & 255;
    }
    byteRenderer(rgb, oldImage);
    pixels.write(rgb);
    for (let i = 0; i < oldImage.data.length; i++) {
      if (oldImage.data[i] !== newImage.data[i]) throw new Error("RGBA mismatch at " + i);
    }
    const times = [[],[]];
    // Alternate first position, warm up twice, use eight measured rounds.
    for (let round = 0; round < 10; round++) {
      for (let slot = 0; slot < 2; slot++) {
        const kind = (round + slot) % 2;
        const start = performance.now();
        for (let frame = 0; frame < frames; frame++) {
          rgb[0] = frame;
          if (kind === 0) {
            byteRenderer(rgb, oldImage);
            ctx.putImageData(oldImage, 0, 0);
          } else if (pixels.write(rgb)) {
            ctx.putImageData(newImage, 0, 0);
          }
        }
        const elapsed = performance.now() - start;
        if (round >= 2) times[kind].push(elapsed / frames);
      }
    }
    const median = values => {
      const sorted = [...values].sort((a,b) => a - b);
      return (sorted[3] + sorted[4]) / 2;
    };
    return {width, height, frames, old_ms: median(times[0]), new_ms: median(times[1]), times};
  }
  const result = [measure(288,512,48),measure(576,1024,48),measure(960,1728,24)];
  document.body.appendChild(document.createElement("pre")).textContent = JSON.stringify(result);
}

const dir = await mkdtemp(join(tmpdir(), "LocAvatarPixelBench-"));
try {
  const module = await readFile(new URL("../src/lib/nativeVideoPixels.ts", import.meta.url), "utf8");
  const body = stripTypeScriptTypes(module).replace("export class", "class");
  const html = join(dir, "bench.html");
  await writeFile(html, "<!doctype html><meta charset=utf-8><body><script>" +
    body + "\n(" + bench.toString() + ")(OpaqueRgbPixels)</script>");
  const edge = process.env.LOCAVATAR_TEST_EDGE ?? join(
    process.env["ProgramFiles(x86)"] ?? "C:/Program Files (x86)", "Microsoft", "Edge", "Application", "msedge.exe");
  const result = spawnSync(edge, [
    "--headless=new", "--disable-gpu", "--disable-background-networking", "--no-first-run",
    "--no-default-browser-check", "--user-data-dir=" + join(dir, "profile"), "--dump-dom",
    pathToFileURL(html).href,
  ], { encoding:"utf8", windowsHide:true, timeout:120_000 });
  if (result.error) throw result.error;
  assert.equal(result.status, 0, result.stderr);
  const report = result.stdout.match(/<pre>(\[[^<]+\])<\/pre>/u);
  assert.ok(report, result.stderr || "Edge did not return measurements");
  console.log(JSON.stringify(JSON.parse(report[1]), null, 2));
} finally {
  await rm(dir, {force:true, recursive:true, maxRetries:8, retryDelay:200});
}
