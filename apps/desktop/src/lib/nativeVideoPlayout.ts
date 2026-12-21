const HEADER_BYTES = 17;
const AUDIO_SAMPLE_RATE = 48_000;
const MAX_QUEUED_VIDEO_BYTES = 128 * 1024 * 1024;
// The native reply protocol currently limits each turn to twelve seconds at 24 fps.
const MAX_QUEUED_VIDEO_FRAMES = 12 * 24;

export interface NativeVideoFrame {
  width: number;
  height: number;
  rgb: Uint8Array;
}

export interface NativeFrame extends NativeVideoFrame {
  pcm: DataView;
}

export function decodeNativeFrame(buf: ArrayBuffer): NativeFrame | null {
  if (buf.byteLength < HEADER_BYTES) return null;
  const view = new DataView(buf);
  if (view.getUint8(0) !== 1) return null;
  const width = view.getUint32(1, true);
  const height = view.getUint32(5, true);
  const rgbLen = view.getUint32(9, true);
  const pcmLen = view.getUint32(13, true);
  if (!width || !height || rgbLen !== width * height * 3 ||
      HEADER_BYTES + rgbLen + pcmLen !== buf.byteLength ||
      !pcmLen || pcmLen % 4) return null;
  return {
    width, height,
    rgb: new Uint8Array(buf, HEADER_BYTES, rgbLen),
    pcm: new DataView(buf, HEADER_BYTES + rgbLen, pcmLen),
  };
}

export function scheduleNativeAudio(
  ctx: AudioContext, pcm: DataView, previousEnd: number,
): { at: number; end: number } {
  const samples = pcm.byteLength / 4;
  const audio = ctx.createBuffer(2, samples, AUDIO_SAMPLE_RATE);
  const left = audio.getChannelData(0);
  const right = audio.getChannelData(1);
  for (let i = 0; i < samples; i++) {
    left[i] = pcm.getInt16(i * 4, true) / 32768;
    right[i] = pcm.getInt16(i * 4 + 2, true) / 32768;
  }
  const source = ctx.createBufferSource();
  source.buffer = audio;
  source.connect(ctx.destination);
  const at = Math.max(ctx.currentTime + 0.020, previousEnd);
  source.start(at);
  return { at, end: at + audio.duration };
}

type Timed<T> = { frame: T; bytes: number; at: number };

// Video follows the already-scheduled audio time. Idle is latest-only and silent;
// the server's "rendered" and "idle" events describe production, not playback.
export class NativeVideoPlayout<T> {
  private queue: Timed<T>[] = [];
  private bytes = 0;
  private audioEnd = 0;
  private idle?: T;
  private speech = false;
  private readonly maxBytes: number;
  private readonly maxFrames: number;

  constructor(maxBytes = MAX_QUEUED_VIDEO_BYTES, maxFrames = MAX_QUEUED_VIDEO_FRAMES) {
    this.maxBytes = maxBytes;
    this.maxFrames = maxFrames;
  }

  get speaking() { return this.speech; }
  get needsRefresh() { return this.queue.length > 0 || (!this.speech && this.idle !== undefined); }

  beginSpeech() {
    this.speech = true;
    this.idle = undefined;
  }

  endSpeech() { this.speech = false; }

  pushIdle(frame: T) { this.idle = frame; }

  pushSpeech(frame: T, bytes: number, at: number, end: number, audioNow?: number): boolean {
    // Keep the audio tail even if video exceeds its buffer budget.
    this.audioEnd = end;
    if (bytes > this.maxBytes) return false;
    // On a delayed paint, the next refresh could only present the latest due
    // frame anyway. Reclaim its superseded predecessors before rejecting new
    // video. Never discard that latest frame or any future frame here.
    if (audioNow !== undefined) {
      while (this.lacksCapacity(bytes) && this.queue.length > 1 && this.queue[1].at <= audioNow) {
        this.bytes -= this.queue.shift()!.bytes;
      }
    }
    if (this.lacksCapacity(bytes)) return false;
    this.queue.push({ frame, bytes, at });
    this.bytes += bytes;
    return true;
  }

  private lacksCapacity(bytes: number): boolean {
    return this.queue.length >= this.maxFrames || this.bytes + bytes > this.maxBytes;
  }

  takeFrame(now: number): T | undefined {
    let due: T | undefined;
    while (this.queue.length && this.queue[0].at <= now) {
      const item = this.queue.shift()!;
      this.bytes -= item.bytes;
      due = item.frame;
    }
    if (due !== undefined) return due;
    if (!this.speech && !this.queue.length && now >= this.audioEnd) {
      const idle = this.idle;
      this.idle = undefined;
      return idle;
    }
  }

  reset() {
    this.queue = [];
    this.bytes = 0;
    this.audioEnd = 0;
    this.idle = undefined;
    this.speech = false;
  }
}
