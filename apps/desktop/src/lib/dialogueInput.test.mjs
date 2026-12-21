// From apps/desktop: node --experimental-strip-types --test src/lib/dialogueInput.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { DialogueInput } from "./dialogueInput.ts";

function microphone() {
  const track = Object.assign(new EventTarget(), {
    readyState: "live",
    enabled: true,
    stop() { this.readyState = "ended"; },
  });
  return { getTracks: () => [track], getAudioTracks: () => [track], track };
}

test("text never asks for or holds a microphone", async () => {
  let calls = 0;
  const input = new DialogueInput(async () => { calls++; return microphone(); });
  assert.equal((await input.select("text")).mode, "text");
  assert.equal(calls, 0);
  assert.equal(input.stream, null);
});

for (const [name, reason] of [
  ["NotAllowedError", "denied"], ["NotFoundError", "missing"], ["NotReadableError", "unavailable"],
]) {
  test(name + " falls back to text without a retry", async () => {
    let calls = 0;
    const input = new DialogueInput(async () => { calls++; throw new DOMException("mic", name); });
    assert.deepEqual(await input.select("voice"), { mode: "text", reason });
    await input.select("text");
    assert.equal(calls, 1);
  });
}

test("switching to text releases capture and ignores old events", async () => {
  const mic = microphone();
  const input = new DialogueInput(async () => mic);
  const onLost = () => assert.fail("detached track reported a disconnect");
  assert.equal((await input.select("voice", onLost)).mode, "voice");
  assert.equal(input.stream, mic);
  await input.select("text");
  assert.equal(mic.track.readyState, "ended");
  mic.track.dispatchEvent(new Event("ended"));
  assert.equal(input.stream, null);
});

test("device removal drops capture and notifies once", async () => {
  const mic = microphone();
  let count = 0;
  const input = new DialogueInput(async () => mic);
  await input.select("voice", () => count++);
  mic.track.dispatchEvent(new Event("ended"));
  mic.track.dispatchEvent(new Event("ended"));
  assert.equal(count, 1);
  assert.equal(input.stream, null);
});

test("a permission prompt resolved after stop cannot reactivate the mic", async () => {
  const mic = microphone();
  const { promise, resolve } = Promise.withResolvers();
  const input = new DialogueInput(() => promise);
  const pending = input.select("voice");
  input.reset();
  resolve(mic);
  assert.equal(await pending, null);
  assert.equal(mic.track.readyState, "ended");
  assert.equal(input.stream, null);
});
