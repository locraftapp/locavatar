export type HostOS = "linux" | "windows" | "macos" | "web";

export interface PlatformInfo {
  os: HostOS;
  arch: string;
  gpu_summary: string;
  recommended_backend: string;
}

export interface BackendState {
  running: boolean;
  endpoint: string;
  pid: number | null;
}

export interface StartBackendArgs {
  python_path: string;
  script_path: string;
  engine_path: string;
  model_root: string;
  image_path: string;
  work_dir: string;
  host?: string;
  port?: number;
}

export interface ModelComponentStatus {
  id: string;
  name: string;
  category: string;
  rel_path: string;
  exists: boolean;
  size_bytes: number;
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
  };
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

export async function pickFileDialog(filters?: { name: string; extensions: string[] }[]): Promise<string | null> {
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
