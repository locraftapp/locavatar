import type { VoiceEntry } from "./api";
import type { Locale } from "./i18n";

function writeAscii(view: DataView, offset: number, str: string) {
  for (let i = 0; i < str.length; i++) {
    view.setUint8(offset + i, str.charCodeAt(i));
  }
}

function encodeStereoWav48k(left: Float32Array, right: Float32Array): Uint8Array {
  const numFrames = Math.min(left.length, right.length);
  const dataSize = numFrames * 2 * 2; // 2 channels * 16-bit
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + dataSize, true);
  writeAscii(view, 8, "WAVE");
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 2, true); // Stereo
  view.setUint32(24, 48000, true); // 48kHz
  view.setUint32(28, 48000 * 4, true); // byte rate
  view.setUint16(32, 4, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeAscii(view, 36, "data");
  view.setUint32(40, dataSize, true);

  let pos = 44;
  for (let i = 0; i < numFrames; i++) {
    const l = Math.max(-1, Math.min(1, left[i]));
    const r = Math.max(-1, Math.min(1, right[i]));
    view.setInt16(pos, l < 0 ? l * 0x8000 : l * 0x7fff, true);
    view.setInt16(pos + 2, r < 0 ? r * 0x8000 : r * 0x7fff, true);
    pos += 4;
  }

  return new Uint8Array(buffer);
}

/**
 * Decode any browser-supported audio blob (WAV/MP3/WebM/OGG/M4A) to a 48kHz stereo 16-bit WAV
 * capped at 15 seconds. Falls back to raw bytes (handled by Rust ffmpeg fallback for video containers).
 */
export async function blobToWav48kBytes(blob: Blob): Promise<Uint8Array> {
  const rawBuf = await blob.arrayBuffer();
  try {
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    const decodeCtx = new AudioCtx();
    try {
      const decoded = await decodeCtx.decodeAudioData(rawBuf.slice(0));
      const duration = Math.min(decoded.duration, 15.0);
      const targetFrames = Math.max(1, Math.round(duration * 48000));
      const offline = new OfflineAudioContext(2, targetFrames, 48000);
      const src = offline.createBufferSource();
      src.buffer = decoded;
      src.connect(offline.destination);
      src.start(0);
      const rendered = await offline.startRendering();
      const ch0 = rendered.getChannelData(0);
      const ch1 = rendered.numberOfChannels > 1 ? rendered.getChannelData(1) : ch0;
      return encodeStereoWav48k(ch0, ch1);
    } finally {
      await decodeCtx.close().catch(() => {});
    }
  } catch {
    return new Uint8Array(rawBuf);
  }
}

export function getVoiceTraits(v: VoiceEntry): {
  langCode: "zh" | "en" | "ja" | null;
  genderCode: "male" | "female" | "cloned" | null;
} {
  const g = (v.group || "").toLowerCase();
  const genderRaw = (v.gender || "").toLowerCase();
  const label = (v.label || "").trim();

  let langCode: "zh" | "en" | "ja" | null = null;
  if (v.language === "zh" || g.includes("chinese") || /^cn\b/i.test(label)) {
    langCode = "zh";
  } else if (v.language === "en" || g.includes("english") || /^en\b/i.test(label)) {
    langCode = "en";
  } else if (v.language === "ja" || g.includes("japanese") || /^jp\b/i.test(label)) {
    langCode = "ja";
  }

  let genderCode: "male" | "female" | "cloned" | null = null;
  if (v.cloned || g === "custom" || g === "cloned" || genderRaw === "cloned") {
    genderCode = "cloned";
  } else if (genderRaw === "female" || g.includes("female")) {
    genderCode = "female";
  } else if (genderRaw === "male" || g.includes("male")) {
    genderCode = "male";
  }

  return { langCode, genderCode };
}

export function formatVoiceTag(v: VoiceEntry, locale: Locale): string {
  const { langCode, genderCode } = getVoiceTraits(v);
  if (genderCode === "cloned") {
    return locale === "zh" ? "克隆" : "Cloned";
  }
  const parts: string[] = [];
  if (langCode) {
    if (locale === "zh") {
      parts.push(langCode === "zh" ? "中" : langCode === "en" ? "英" : "日");
    } else {
      parts.push(langCode === "zh" ? "ZH" : langCode === "en" ? "EN" : "JP");
    }
  }
  if (genderCode) {
    if (locale === "zh") {
      parts.push(genderCode === "female" ? "女" : "男");
    } else {
      parts.push(genderCode === "female" ? "Female" : "Male");
    }
  }
  return parts.join("·");
}

export function formatVoiceDisplayName(v: VoiceEntry, locale: Locale): string {
  const cleanLabel = (v.label || v.id).replace(/^(CN|EN|JP)\s+/i, "").trim();
  const baseName = cleanLabel || v.id;
  const tag = formatVoiceTag(v, locale);
  if (!tag) return baseName;
  return locale === "zh" ? `${baseName}（${tag}）` : `${baseName} (${tag})`;
}

export function inferLanguageFromVoice(v?: VoiceEntry | null): "zh" | "en" {
  if (!v) return "zh";
  const { langCode } = getVoiceTraits(v);
  return langCode === "en" ? "en" : "zh";
}
