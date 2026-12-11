export interface VoiceEntry {
  id: string;
  label: string;
  group?: string;
  gender?: string;
  language?: string;
  cloned?: boolean;
}

export interface ServerStatus {
  phase: "loading" | "generating_idle" | "generating_intro" | "ready" | "error" | string;
  error?: string | null;
  languages: string[];
  busy: boolean;
  configured_dialogue?: boolean;
  sizes: string[];
  size: string;
  fit: "pad" | "crop";
  avatar_width: number;
  avatar_height: number;
  output_width: number;
  output_height: number;
  voices: VoiceEntry[];
  voice: string;
  server_clock_ms?: number;
}

export interface LlmModelConfig {
  id: string;
  name: string;
  endpoint: string;
  model: string;
  api_key: string;
}

export interface LiveMetrics {
  endToSpeakMs?: number;
  firstReactionMs?: number;
  llmMs?: number;
  ttsMs?: number;
  viduFirstMs?: number;
  viduTotalMs?: number;
  bufferedFrames?: number;
  totalFrames?: number;
  underrunFrames?: number;
  speculative?: boolean;
}

export function buildApiUrl(baseEndpoint: string, path: string): string {
  const clean = baseEndpoint.trim().replace(/\/+$/, "");
  if (!clean) return path;
  return `${clean}${path}`;
}

export async function fetchStatus(baseEndpoint: string): Promise<ServerStatus> {
  const res = await fetch(buildApiUrl(baseEndpoint, "/api/avatar-live/status"));
  if (!res.ok) throw new Error(`Status HTTP ${res.status}`);
  return res.json();
}

export async function updatePortrait(
  baseEndpoint: string,
  params: { size: string; fit: "pad" | "crop"; file?: File | null }
): Promise<void> {
  const fd = new FormData();
  fd.append("size", params.size);
  fd.append("fit", params.fit);
  if (params.file) {
    fd.append("portrait", params.file);
  }
  const res = await fetch(buildApiUrl(baseEndpoint, "/api/avatar-live/portrait"), {
    method: "POST",
    body: fd,
  });
  if (!res.ok) {
    const err = await res.text();
    throw new Error(err || `Portrait HTTP ${res.status}`);
  }
}

export async function switchVoice(baseEndpoint: string, voice: string): Promise<void> {
  const res = await fetch(buildApiUrl(baseEndpoint, "/api/avatar-live/voice"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ voice }),
  });
  if (!res.ok) {
    throw new Error(await res.text());
  }
}

export async function cloneVoiceDraft(
  baseEndpoint: string,
  audioBlob: Blob,
  filename = "sample.webm"
): Promise<{ clone_id: string; frames: number; duration_s: number }> {
  const fd = new FormData();
  fd.append("audio", audioBlob, filename);
  fd.append("preview_only", "1");
  const res = await fetch(buildApiUrl(baseEndpoint, "/api/avatar-live/voice/clone"), {
    method: "POST",
    body: fd,
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function previewClonedVoice(
  baseEndpoint: string,
  cloneId: string,
  text: string
): Promise<Blob> {
  const res = await fetch(buildApiUrl(baseEndpoint, "/api/avatar-live/voice/preview"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ clone_id: cloneId, text }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.blob();
}

export async function saveClonedVoice(
  baseEndpoint: string,
  cloneId: string,
  name: string
): Promise<{ voice: string; voices: VoiceEntry[] }> {
  const res = await fetch(buildApiUrl(baseEndpoint, "/api/avatar-live/voice/save"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ clone_id: cloneId, name }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function testLlmModel(
  baseEndpoint: string,
  cfg: { endpoint: string; model: string; api_key: string }
): Promise<{ reply: string; milliseconds: number }> {
  const res = await fetch(buildApiUrl(baseEndpoint, "/api/avatar-live/llm/test"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(cfg),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}
