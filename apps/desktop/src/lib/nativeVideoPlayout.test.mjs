import test from "node:test";
import assert from "node:assert/strict";
import { decodeNativeFrame, NativeVideoPlayout, scheduleNativeAudio } from "./nativeVideoPlayout.ts";

test("a half-second burst is shown one frame at a time from the audio clock", () => {
  const playout = new NativeVideoPlayout();
  playout.beginSpeech();
  for (let i = 0; i < 12; i++) {
    const at = 0.020 + i / 24;
    playout.pushSpeech(i, 1, at, at + 1 / 24);
  }
  playout.endSpeech();
  const presented = [];
  for (let tick = 0; tick < 33; tick++) {
    const frame = playout.takeFrame(tick / 60);
    if (frame !== undefined) presented.push(frame);
  }
  assert.deepEqual(presented, [...Array(12).keys()]);
});

test("refresh lag presents only the latest due video frame, never a future one", () => {
  const playout = new NativeVideoPlayout();
  playout.beginSpeech();
  for (let i = 0; i < 5; i++) playout.pushSpeech(i, 1, i / 24, (i + 1) / 24);
  assert.equal(playout.takeFrame(0.09), 2);
  assert.equal(playout.takeFrame(0.10), undefined);
  assert.equal(playout.takeFrame(0.125), 3);
});

test("the latest idle frame cannot overwrite queued speech or its audio tail", () => {
  const playout = new NativeVideoPlayout();
  playout.beginSpeech();
  playout.pushSpeech("speech 1", 1, 1, 1 + 1 / 24);
  playout.pushSpeech("speech 2", 1, 1 + 1 / 24, 1 + 2 / 24);
  playout.endSpeech();
  playout.pushIdle("idle 1");
  playout.pushIdle("idle newest");
  assert.equal(playout.takeFrame(1), "speech 1");
  assert.equal(playout.takeFrame(1.05), "speech 2");
  assert.equal(playout.takeFrame(1.08), undefined);
  assert.equal(playout.needsRefresh, true);
  assert.equal(playout.takeFrame(1.09), "idle newest");
  assert.equal(playout.needsRefresh, false);
});

test("starting another reply does not erase the current speech tail", () => {
  const playout = new NativeVideoPlayout();
  playout.beginSpeech();
  playout.pushSpeech("first", 1, 1, 1.01);
  playout.endSpeech();
  playout.pushIdle("old idle");
  playout.beginSpeech();
  playout.pushSpeech("second", 1, 1.02, 1.03);
  assert.equal(playout.takeFrame(1), "first");
  assert.equal(playout.takeFrame(1.015), undefined);
  assert.equal(playout.takeFrame(1.02), "second");
  playout.endSpeech();
  assert.equal(playout.takeFrame(1.04), undefined);
});

test("bounded buffering retains early ordered frames under memory pressure", () => {
  const playout = new NativeVideoPlayout(10, 2);
  playout.beginSpeech();
  assert.equal(playout.pushSpeech("first", 4, 1, 1.01), true);
  assert.equal(playout.pushSpeech("exceeds byte budget", 7, 1.01, 1.02), false);
  assert.equal(playout.pushSpeech("second", 6, 1.02, 1.03), true);
  assert.equal(playout.pushSpeech("exceeds packet budget", 1, 1.03, 1.04), false);
  assert.equal(playout.takeFrame(1.025), "second");
  assert.equal(playout.pushSpeech("memory reusable", 10, 1.04, 1.05), true);
  assert.equal(playout.takeFrame(1.04), "memory reusable");
});

test("reset discards all prior generation frames and deadlines", () => {
  const playout = new NativeVideoPlayout();
  playout.beginSpeech();
  playout.pushSpeech("old speech", 1, 100, 101);
  playout.endSpeech();
  playout.pushIdle("old idle");
  playout.reset();
  assert.equal(playout.speaking, false);
  assert.equal(playout.needsRefresh, false);
  assert.equal(playout.takeFrame(1000), undefined);
  playout.pushIdle("new idle");
  assert.equal(playout.takeFrame(0), "new idle");
});

test("invalid packet length, dimensions, or PCM alignment is rejected", () => {
  const buffer = new ArrayBuffer(24), v = new DataView(buffer);
  v.setUint8(0, 1);
  v.setUint32(1, 1, true);
  v.setUint32(5, 1, true);
  v.setUint32(9, 3, true);
  v.setUint32(13, 4, true);
  v.setUint8(17, 42);
  v.setInt16(20, 2048, true);
  assert.equal(decodeNativeFrame(buffer)?.rgb[0], 42);
  assert.equal(decodeNativeFrame(buffer)?.pcm.getInt16(0, true), 2048);
  assert.equal(decodeNativeFrame(buffer.slice(0, -1)), null);
  v.setUint32(1, 0xFFFFFFFF, true);
  assert.equal(decodeNativeFrame(buffer), null);
  v.setUint32(1, 1, true);
  v.setUint32(13, 3, true);
  assert.equal(decodeNativeFrame(buffer), null);
});

test("a stalled refresh releases only frames superseded on the running audio clock", () => {
  const bounded = new NativeVideoPlayout(12, 3);
  const reference = new NativeVideoPlayout(30, 10);
  const frames = [
    ["A", 4, 1, 1.04], ["B", 4, 1.04, 1.08], ["C", 4, 1.08, 1.12],
    ["D", 4, 1.12, 1.16],
  ];
  for (const playout of [bounded, reference]) {
    playout.beginSpeech();
    for (const frame of frames.slice(0, 3)) assert.equal(playout.pushSpeech(...frame, 0.98), true);
    // rAF has not run since those first packets arrived; audio has kept playing.
    assert.equal(playout.pushSpeech(...frames[3], 1.05), true);
    playout.endSpeech();
    playout.pushIdle("idle");
  }
  const probes = [1.05, 1.06, 1.08, 1.12, 1.15, 1.16];
  assert.deepEqual(probes.map(clock => bounded.takeFrame(clock)),
    probes.map(clock => reference.takeFrame(clock)));
});

test("a full video queue keeps future frames and the latest due frame", () => {
  for (const clock of [undefined, 0.99, 1.02]) {
    const playout = new NativeVideoPlayout(12, 3);
    playout.beginSpeech();
    for (const n of [0, 1, 2]) {
      assert.equal(playout.pushSpeech(n, 4, 1 + n * .04, 1.04 + n * .04, clock), true);
    }
    assert.equal(playout.pushSpeech(3, 4, 1.12, 1.16, clock), false);
    playout.endSpeech();
    playout.pushIdle("idle");
    assert.deepEqual([1,1.04,1.08,1.15,1.16].map(t=>playout.takeFrame(t)), [0,1,2,undefined,"idle"]);
  }
});

test("cancelling a stalled generation clears its video budget and audio deadlines", () => {
  const playout = new NativeVideoPlayout(2, 2);
  playout.beginSpeech();
  assert.equal(playout.pushSpeech("a", 1, 4, 5, 3), true);
  assert.equal(playout.pushSpeech("b", 1, 5, 6, 3), true);
  assert.equal(playout.pushSpeech("c", 1, 6, 7, 5.5), true);
  playout.reset();
  playout.beginSpeech();
  assert.equal(playout.pushSpeech("new", 2, 0.02, 0.03, 0), true);
  playout.endSpeech();
  playout.pushIdle("new idle");
  assert.deepEqual([0,0.02,0.029,0.03,99].map(t=>playout.takeFrame(t)),
    [undefined,"new",undefined,"new idle",undefined]);
});

test("video pressure leaves PCM channels, ordering and audio tail unchanged", () => {
  const played = [];
  const ctx = {
    currentTime: 0,
    createBuffer(channels, samples, rate) {
      assert.equal(channels, 2);
      const planes = Array.from({length: channels}, () => new Float32Array(samples));
      return {duration: samples / rate, getChannelData: i => planes[i], planes};
    },
    createBufferSource() {
      return {connect() {}, start(at) {played.push({at, planes: this.buffer.planes});}};
    },
    destination: {},
  };
  const playout = new NativeVideoPlayout(2, 2);
  playout.beginSpeech();
  let end = 0;
  const accepted = [];
  for (let n = 0; n < 3; n++) {
    const pcm = new DataView(new ArrayBuffer(8000));
    pcm.setInt16(0, 4096 + n * 1024, true);
    pcm.setInt16(2, -8192 - n * 1024, true);
    const next = scheduleNativeAudio(ctx, pcm, end);
    end = next.end;
    accepted.push(playout.pushSpeech(n, 1, next.at, end, ctx.currentTime));
  }
  assert.deepEqual(accepted, [true,true,false]);
  assert.deepEqual(played.map(x=>x.at), [0.02, 0.02 + 1/24, 0.02 + 1/24 + 1/24]);
  assert.deepEqual(played.map(x=>x.planes.map(p=>p[0])), [[.125,-.25],[.15625,-.28125],[.1875,-.3125]]);
  playout.endSpeech();
  playout.pushIdle("idle");
  assert.equal(playout.takeFrame(0.08), 1);
  assert.equal(playout.takeFrame(end - 0.0001), undefined);
  assert.equal(playout.takeFrame(end), "idle");
});

test("NanoVSR 24-fps burst fits after reclaiming old frames without increasing the 128 MiB cap", () => {
  const bounded = new NativeVideoPlayout();
  const reference = new NativeVideoPlayout(512 * 1024 * 1024, 12 * 24);
  const frameBytes = 576 * 1024 * 3 + 8000 + 17;
  assert.equal(Math.floor(128 * 1024 * 1024 / frameBytes), 75);
  for (const playout of [bounded, reference]) {
    playout.beginSpeech();
    // Descriptors reserve their exact packet size in the queue. No synthetic
    // 149 MiB of pixel allocation is needed to exercise the same limit.
    for (let frame = 0; frame < 84; frame++) {
      const at = 0.020 + frame / 24;
      assert.equal(playout.pushSpeech(frame, frameBytes, at, at + 1 / 24, frame < 72 ? 0 : 2.4), true);
    }
    playout.endSpeech();
  }
  const actual = [], control = [];
  for (let tick = 144; tick < 220; tick++) {
    const clock = tick / 60;
    const received = bounded.takeFrame(clock);
    const expected = reference.takeFrame(clock);
    if (received !== undefined) actual.push(received);
    if (expected !== undefined) control.push(expected);
  }
  assert.deepEqual(actual, control);
  assert.deepEqual(actual, Array.from({length: 27},(_, i) => i + 57));
});
