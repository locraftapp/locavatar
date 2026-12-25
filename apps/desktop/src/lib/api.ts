export interface VoiceEntry {
  id: string;
  label: string;
  group?: string;
  gender?: string;
  language?: string;
  cloned?: boolean;
}

export interface VideoEngineOption {
  key: string;
  name: string;
  available?: boolean;
  models_ready?: boolean;
  binary_ready?: boolean;
  reason?: string | null;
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
  video_engine?: string;
  video_engines?: VideoEngineOption[];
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

export function buildWsUrl(baseEndpoint: string, path: string): string {
  const clean = baseEndpoint.trim().replace(/\/+$/, "");
  if (!clean) {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${window.location.host}${path}`;
  }
  return `${clean.replace(/^http/i, "ws")}${path}`;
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

export async function switchVideoEngine(
  baseEndpoint: string,
  engine: string
): Promise<{ video_engine?: string; phase?: string; unchanged?: boolean }> {
  const res = await fetch(buildApiUrl(baseEndpoint, "/api/avatar-live/engine"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ engine }),
  });
  if (!res.ok) {
    const err = await res.text();
    throw new Error(err || `Engine switch HTTP ${res.status}`);
  }
  return res.json();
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

export interface VideoEditModelOption {
  id: string;
  name: string;
  available?: boolean;
}

export interface VideoEditMetrics {
  gpu?: string;
  engine?: string;
  width?: number;
  height?: number;
  steady_fps?: number;
  e2e_fps?: number;
  mean_steady_ms?: number;
  vram_used_gib?: number;
  frames?: number;
  total_s?: number;
}

export interface TryOnPreset {
  id: string;
  title_zh: string;
  title_en: string;
  tag: string;
  prompt_en: string;
  prompt_zh: string;
  input_url: string;
  garment_url: string;
  cached_output_url: string | null;
  cached_metrics: VideoEditMetrics | null;
  has_cond?: boolean;
}

export interface TryOnStatus {
  available: boolean;
  busy: boolean;
  engine_name: string;
  models?: VideoEditModelOption[];
  resolutions?: string[];
  default_resolution?: string;
  vsr_available?: boolean;
  live_stream_available?: boolean;
  repo_url?: string;
  hf_model_url?: string;
  presets: TryOnPreset[];
  last_metrics: VideoEditMetrics | null;
}

export interface SwapPreset {
  id: string;
  title_zh: string;
  title_en: string;
  tag: string;
  input_url: string;
  ref_url: string;
  cached_outputs: Record<string, string>;
  cached_metrics: Record<string, VideoEditMetrics>;
}

export interface SwapStatus {
  available: boolean;
  busy: boolean;
  engine_name: string;
  models?: VideoEditModelOption[];
  resolutions?: string[];
  default_resolution?: string;
  vsr_available?: boolean;
  live_stream_available?: boolean;
  repo_url?: string;
  upstream_url?: string;
  presets: SwapPreset[];
  last_metrics: VideoEditMetrics | null;
}

export async function fetchTryOnStatus(baseEndpoint: string): Promise<TryOnStatus> {
  const res = await fetch(buildApiUrl(baseEndpoint, "/api/tryon/status"));
  if (!res.ok) throw new Error(`Try-On status HTTP ${res.status}`);
  return res.json();
}

export async function runTryOnJob(
  baseEndpoint: string,
  form: FormData,
  signal?: AbortSignal
): Promise<{
  input_url: string;
  garment_url: string;
  output_url: string;
  metrics: VideoEditMetrics;
}> {
  const res = await fetch(buildApiUrl(baseEndpoint, "/api/tryon/run"), {
    method: "POST",
    body: form,
    signal,
  });
  if (!res.ok) {
    const err = await res.text();
    throw new Error(err || `Try-On HTTP ${res.status}`);
  }
  return res.json();
}

export async function fetchSwapStatus(baseEndpoint: string): Promise<SwapStatus> {
  const res = await fetch(buildApiUrl(baseEndpoint, "/api/swap/status"));
  if (!res.ok) throw new Error(`Swap status HTTP ${res.status}`);
  return res.json();
}

export async function runSwapJob(
  baseEndpoint: string,
  form: FormData,
  signal?: AbortSignal
): Promise<{
  input_url: string;
  ref_url: string;
  output_url: string;
  metrics: VideoEditMetrics;
}> {
  const res = await fetch(buildApiUrl(baseEndpoint, "/api/swap/run"), {
    method: "POST",
    body: form,
    signal,
  });
  if (!res.ok) {
    const err = await res.text();
    throw new Error(err || `Swap HTTP ${res.status}`);
  }
  return res.json();
}
