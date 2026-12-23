import type { VoiceEntry } from "./api";

export type HostOS = "linux" | "windows" | "macos" | "web";

export type HardwareStatus = "supported" | "limited_vram" | "unsupported";

export interface PlatformInfo {
  os: HostOS;
  arch: string;
  gpu_summary: string;
  recommended_backend: string;
  disk_free_bytes: number;
  disk_total_bytes: number;
  gpu_vendor?: string;
  gpu_arch?: string;
  vram_total_bytes?: number;
  hip_runtime_ready?: boolean;
  hardware_status?: HardwareStatus;
  hardware_warning_zh?: string | null;
  hardware_warning_en?: string | null;
  supported_arches?: string[];
}

export interface DefaultPaths {
  project_root: string;
  model_root: string;
  h3_model_root: string;
  wearact_model_root?: string;
  loxi_model_root?: string;
  work_dir: string;
  engine_path: string;
  h3_engine_path: string;
  wearact_engine_path?: string;
  loxi_engine_path?: string;
  image_path: string;
}

export interface BackendState {
  running: boolean;
  endpoint: string;
  pid: number | null;
}

export interface StartBackendArgs {
  engine_path: string;
  model_root: string;
  image_path: string;
  work_dir: string;
  port?: number;
  h3_engine_path?: string;
  h3_model_root?: string;
  wearact_engine_path?: string;
  wearact_model_root?: string;
  loxi_engine_path?: string;
  loxi_model_root?: string;
  video_engine?: string;
}

export interface ModelComponentStatus {
  id: string;
  name: string;
  category: string;
  rel_path: string;
  exists: boolean;
  size_bytes: number;
}

export interface ModelFamilyStatus {
  id: string;
  name: string;
  description_zh: string;
  description_en: string;
  status: "active" | "planned" | string;
  ready_count: number;
  total_count: number;
  total_size_bytes: number;
  components: ModelComponentStatus[];
}

export interface ModelModuleStatus {
  id: string;
  name_zh: string;
  name_en: string;
  subtitle_zh: string;
  subtitle_en: string;
  families: ModelFamilyStatus[];
}

export interface MossVoiceCatalog {
  ready: boolean;
  model_exists: boolean;
  moss_dir: string;
  default_voice: string;
  voices: VoiceEntry[];
  error: string | null;
}

export function isTauriEnv(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

async function tauriInvoke<T>(cmd: string, args?: Record<string, unknown>): Promise<T> {
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<T>(cmd, args);
}

export async function getPlatformInfo(): Promise<PlatformInfo> {
  if (isTauriEnv()) {
    try {
      const info = await tauriInvoke<PlatformInfo>("get_platform_info");
      return info;
    } catch {
      // fall through
    }
  }
  const ua = navigator.userAgent.toLowerCase();
  let os: HostOS = "linux";
  if (ua.includes("mac")) os = "macos";
  else if (ua.includes("win")) os = "windows";
  return {
    os,
    arch: "x86_64",
    gpu_summary: "Web Bridge",
    recommended_backend: "Local Server",
    disk_free_bytes: 0,
    disk_total_bytes: 0,
    hardware_status: "supported",
    hardware_warning_zh: null,
    hardware_warning_en: null,
  };
}

export async function getDefaultPaths(): Promise<DefaultPaths | null> {
  if (!isTauriEnv()) return null;
  try {
    return await tauriInvoke<DefaultPaths>("get_default_paths");
  } catch {
    return null;
  }
}

export async function getDefaultPosterBlob(imagePath?: string): Promise<Blob | null> {
  if (!isTauriEnv()) return null;
  try {
    const bytes = await tauriInvoke<number[]>("get_default_poster", {
      imagePath: imagePath || null,
    });
    return new Blob([new Uint8Array(bytes)], { type: "image/png" });
  } catch {
    return null;
  }
}

export async function minimizeWindow(): Promise<void> {
  if (!isTauriEnv()) return;
  const { getCurrentWindow } = await import("@tauri-apps/api/window");
  await getCurrentWindow().minimize();
}

export async function toggleMaximizeWindow(): Promise<void> {
  if (!isTauriEnv()) return;
  const { getCurrentWindow } = await import("@tauri-apps/api/window");
  await getCurrentWindow().toggleMaximize();
}

export async function closeWindow(): Promise<void> {
  if (!isTauriEnv()) return;
  const { getCurrentWindow } = await import("@tauri-apps/api/window");
  await getCurrentWindow().close();
}

export async function startDragWindow(): Promise<void> {
  if (!isTauriEnv()) return;
  const { getCurrentWindow } = await import("@tauri-apps/api/window");
  await getCurrentWindow().startDragging();
}

export async function inspectModels(modelRoot: string): Promise<ModelComponentStatus[]> {
  if (isTauriEnv()) {
    return tauriInvoke<ModelComponentStatus[]>("inspect_models", { modelRoot });
  }
  return [];
}

export async function inspectModelsGrouped(
  modelRoot: string,
  h3ModelRoot?: string,
  wearactModelRoot?: string,
  loxiModelRoot?: string,
): Promise<ModelModuleStatus[]> {
  if (isTauriEnv()) {
    return tauriInvoke<ModelModuleStatus[]>("inspect_models_grouped", {
      modelRoot,
      h3ModelRoot: h3ModelRoot?.trim() || null,
      wearactModelRoot: wearactModelRoot?.trim() || null,
      loxiModelRoot: loxiModelRoot?.trim() || null,
    });
  }
  return [];
}

// ---- Standalone Native MOSS TTS & Voice Cloning ----

export async function mossListVoices(
  modelRoot: string,
  workDir: string
): Promise<MossVoiceCatalog> {
  return tauriInvoke<MossVoiceCatalog>("moss_list_voices", { modelRoot, workDir });
}

export async function mossCloneDraft(
  modelRoot: string,
  workDir: string,
  audioBytes: Uint8Array
): Promise<{ clone_id: string; frames: number; duration_s: number }> {
  return tauriInvoke<{ clone_id: string; frames: number; duration_s: number }>("moss_clone_draft", {
    modelRoot,
    workDir,
    audioBytes: Array.from(audioBytes),
  });
}

export async function mossPreviewClone(
  modelRoot: string,
  workDir: string,
  cloneId: string,
  text: string
): Promise<Blob> {
  const bytes = await tauriInvoke<number[]>("moss_preview_clone", {
    modelRoot,
    workDir,
    cloneId,
    text,
  });
  return new Blob([new Uint8Array(bytes)], { type: "audio/wav" });
}

export async function mossPreviewVoice(
  modelRoot: string,
  workDir: string,
  voiceId: string,
  text: string
): Promise<Blob> {
  const bytes = await tauriInvoke<number[]>("moss_preview_voice", {
    modelRoot,
    workDir,
    voiceId,
    text,
  });
  return new Blob([new Uint8Array(bytes)], { type: "audio/wav" });
}

export async function mossSaveClone(
  modelRoot: string,
  workDir: string,
  cloneId: string,
  name: string
): Promise<{ voice: string; voices: VoiceEntry[] }> {
  return tauriInvoke<{ voice: string; voices: VoiceEntry[] }>("moss_save_clone", {
    modelRoot,
    workDir,
    cloneId,
    name,
  });
}

export async function mossDeleteVoice(
  modelRoot: string,
  workDir: string,
  voiceId: string
): Promise<VoiceEntry[]> {
  return tauriInvoke<VoiceEntry[]>("moss_delete_voice", {
    modelRoot,
    workDir,
    voiceId,
  });
}

// ---- Native Live Server ----

export async function getBackendState(): Promise<BackendState> {
  if (isTauriEnv()) {
    return tauriInvoke<BackendState>("get_backend_state");
  }
  return { running: false, endpoint: "http://127.0.0.1:8894", pid: null };
}

export async function getBackendLogs(): Promise<string[]> {
  if (isTauriEnv()) {
    return tauriInvoke<string[]>("get_backend_logs");
  }
  return [];
}

export async function startBackend(args: StartBackendArgs): Promise<BackendState> {
  return tauriInvoke<BackendState>("start_backend", { args });
}

export async function stopBackend(): Promise<void> {
  if (isTauriEnv()) {
    await tauriInvoke<void>("stop_backend");
  }
}

export async function openPathInExplorer(path: string): Promise<void> {
  if (isTauriEnv()) {
    await tauriInvoke<void>("open_path_in_explorer", { path });
  }
}

export async function pickFileDialog(
  filters?: { name: string; extensions: string[] }[]
): Promise<string | null> {
  if (!isTauriEnv()) return null;
  const { open } = await import("@tauri-apps/plugin-dialog");
  const selected = await open({ multiple: false, filters });
  return typeof selected === "string" ? selected : null;
}

export async function pickFolderDialog(): Promise<string | null> {
  if (!isTauriEnv()) return null;
  const { open } = await import("@tauri-apps/plugin-dialog");
  const selected = await open({ directory: true, multiple: false });
  return typeof selected === "string" ? selected : null;
}

/* ------------------------------------------------------------------ */
/* Model provisioning                                                  */
/* ------------------------------------------------------------------ */

export interface ModelComponentStatus {
  id: string;
  label: string;
  required: boolean;
  size_bytes: number;
  present_bytes: number;
  files_done: number;
  files_total: number;
  ready: boolean;
}

export interface ModelStatusReport {
  root: string;
  can_download?: boolean;
  total_bytes: number;
  present_bytes: number;
  ready: boolean;
  engine_available: boolean;
  components: ModelComponentStatus[];
}

export interface ModelProgress {
  component_id: string;
  file: string;
  file_index: number;
  file_total: number;
  downloaded_bytes: number;
  total_bytes: number;
  bytes_per_second: number;
  phase: "download" | "verify" | "done" | "cancelled" | "error";
  message: string | null;
}

export async function getModelStatus(modelRoot: string): Promise<ModelStatusReport | null> {
  if (!isTauriEnv()) return null;
  return tauriInvoke<ModelStatusReport>("models_status", { modelRoot: modelRoot.trim() || null });
}

export async function startModelDownload(components: string[], modelRoot: string): Promise<void> {
  if (!isTauriEnv()) return;
  await tauriInvoke<void>("models_download", { components, modelRoot: modelRoot.trim() || null });
}

export async function cancelModelDownload(): Promise<void> {
  if (!isTauriEnv()) return;
  await tauriInvoke<void>("models_cancel");
}

export async function onModelProgress(
  cb: (p: ModelProgress) => void,
): Promise<() => void> {
  if (!isTauriEnv()) return () => {};
  const { listen } = await import("@tauri-apps/api/event");
  return listen<ModelProgress>("models:progress", (e) => cb(e.payload));
}

export async function onModelsFinished(
  cb: (r: { ok: boolean; error: string | null }) => void,
): Promise<() => void> {
  if (!isTauriEnv()) return () => {};
  const { listen } = await import("@tauri-apps/api/event");
  return listen<{ ok: boolean; error: string | null }>("models:finished", (e) =>
    cb(e.payload),
  );
}

/* ------------------------------------------------------------------ */
/* SenseNova-Realita (H3) model provisioning & component management   */
/* ------------------------------------------------------------------ */

export async function getH3ModelStatus(
  modelRoot: string,
  h3ModelRoot?: string,
): Promise<ModelStatusReport | null> {
  if (!isTauriEnv()) return null;
  return tauriInvoke<ModelStatusReport>("h3_models_status", {
    modelRoot: modelRoot.trim() || null,
    h3ModelRoot: h3ModelRoot?.trim() || null,
  });
}

export async function startH3ModelDownload(
  components: string[],
  modelRoot: string,
  h3ModelRoot?: string,
): Promise<void> {
  if (!isTauriEnv()) return;
  await tauriInvoke<void>("h3_models_download", {
    components,
    modelRoot: modelRoot.trim() || null,
    h3ModelRoot: h3ModelRoot?.trim() || null,
  });
}

export async function cancelH3ModelDownload(): Promise<void> {
  if (!isTauriEnv()) return;
  await tauriInvoke<void>("h3_models_cancel");
}

export async function onH3ModelProgress(
  cb: (p: ModelProgress) => void,
): Promise<() => void> {
  if (!isTauriEnv()) return () => {};
  const { listen } = await import("@tauri-apps/api/event");
  return listen<ModelProgress>("h3-models:progress", (e) => cb(e.payload));
}

export async function onH3ModelsFinished(
  cb: (r: { ok: boolean; error: string | null }) => void,
): Promise<() => void> {
  if (!isTauriEnv()) return () => {};
  const { listen } = await import("@tauri-apps/api/event");
  return listen<{ ok: boolean; error: string | null }>("h3-models:finished", (e) =>
    cb(e.payload),
  );
}

export async function getWearActModelStatus(
  modelRoot: string,
  wearactModelRoot?: string,
): Promise<ModelStatusReport | null> {
  if (!isTauriEnv()) return null;
  return tauriInvoke<ModelStatusReport>("wearact_models_status", {
    modelRoot: modelRoot.trim() || null,
    wearactModelRoot: wearactModelRoot?.trim() || null,
  });
}

export async function startWearActModelDownload(
  components: string[],
  modelRoot: string,
  wearactModelRoot?: string,
): Promise<void> {
  if (!isTauriEnv()) return;
  await tauriInvoke<void>("wearact_models_download", {
    components,
    modelRoot: modelRoot.trim() || null,
    wearactModelRoot: wearactModelRoot?.trim() || null,
  });
}

export async function cancelWearActModelDownload(): Promise<void> {
  if (!isTauriEnv()) return;
  await tauriInvoke<void>("wearact_models_cancel");
}

export async function onWearActModelProgress(
  cb: (p: ModelProgress) => void,
): Promise<() => void> {
  if (!isTauriEnv()) return () => {};
  const { listen } = await import("@tauri-apps/api/event");
  return listen<ModelProgress>("wearact-models:progress", (e) => cb(e.payload));
}

export async function onWearActModelsFinished(
  cb: (r: { ok: boolean; error: string | null }) => void,
): Promise<() => void> {
  if (!isTauriEnv()) return () => {};
  const { listen } = await import("@tauri-apps/api/event");
  return listen<{ ok: boolean; error: string | null }>("wearact-models:finished", (e) =>
    cb(e.payload),
  );
}

export async function getLoxiModelStatus(
  modelRoot: string,
  loxiModelRoot?: string,
): Promise<ModelStatusReport | null> {
  if (!isTauriEnv()) return null;
  return tauriInvoke<ModelStatusReport>("loxi_models_status", {
    modelRoot: modelRoot.trim() || null,
    loxiModelRoot: loxiModelRoot?.trim() || null,
  });
}

export async function startLoxiModelDownload(
  components: string[],
  modelRoot: string,
  loxiModelRoot?: string,
): Promise<void> {
  if (!isTauriEnv()) return;
  await tauriInvoke<void>("loxi_models_download", {
    components,
    modelRoot: modelRoot.trim() || null,
    loxiModelRoot: loxiModelRoot?.trim() || null,
  });
}

export async function cancelLoxiModelDownload(): Promise<void> {
  if (!isTauriEnv()) return;
  await tauriInvoke<void>("loxi_models_cancel");
}

export async function onLoxiModelProgress(
  cb: (p: ModelProgress) => void,
): Promise<() => void> {
  if (!isTauriEnv()) return () => {};
  const { listen } = await import("@tauri-apps/api/event");
  return listen<ModelProgress>("loxi-models:progress", (e) => cb(e.payload));
}

export async function onLoxiModelsFinished(
  cb: (r: { ok: boolean; error: string | null }) => void,
): Promise<() => void> {
  if (!isTauriEnv()) return () => {};
  const { listen } = await import("@tauri-apps/api/event");
  return listen<{ ok: boolean; error: string | null }>("loxi-models:finished", (e) =>
    cb(e.payload),
  );
}

export async function deleteModelComponent(
  manifestKind: "s3" | "h3" | "wearact" | "loxi",
  componentId: string,
  modelRoot: string,
  h3ModelRoot?: string,
  wearactModelRoot?: string,
  loxiModelRoot?: string,
): Promise<number> {
  if (!isTauriEnv()) return 0;
  return tauriInvoke<number>("delete_model_component", {
    manifestKind,
    componentId,
    modelRoot: modelRoot.trim() || null,
    h3ModelRoot: h3ModelRoot?.trim() || null,
    wearactModelRoot: wearactModelRoot?.trim() || null,
    loxiModelRoot: loxiModelRoot?.trim() || null,
  });
}
