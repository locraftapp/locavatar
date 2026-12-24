mod asr;
mod desktop_paths;
mod gpu_probe;
mod h3_native;
mod idle_pacing;
mod llm;
mod local_dialogue;
mod models;
mod portrait;
mod sentencepiece;
mod server;
mod tts;
mod vad;
mod worker;

use serde::{Deserialize, Serialize};
use server::{start_http_server, EnginePaths, NativeEngineState};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tauri::async_runtime::JoinHandle;
use tauri::{Emitter, Manager, State};
use tts::{
    decode_audio_to_stereo_48k, delete_custom_voice_file, encode_wav_stereo_48k, MossTts,
    VoiceInfo, TTS_SAMPLE_RATE,
};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

struct NativeHost {
    engine_state: Option<Arc<NativeEngineState>>,
    server_task: Option<JoinHandle<()>>,
    running: bool,
    endpoint: String,
    logs: Vec<String>,
}

impl Default for NativeHost {
    fn default() -> Self {
        Self {
            engine_state: None,
            server_task: None,
            running: false,
            endpoint: "http://127.0.0.1:8894".to_string(),
            logs: Vec::new(),
        }
    }
}

type SharedHost = Arc<Mutex<NativeHost>>;

#[derive(Default)]
struct StandaloneMossState {
    loaded_moss_dir: Option<PathBuf>,
    loaded_voices_dir: Option<PathBuf>,
    engine: Option<MossTts>,
    drafts: HashMap<String, (Vec<Vec<i32>>, f64)>,
    next_id: u64,
}

type SharedMoss = Arc<tokio::sync::Mutex<StandaloneMossState>>;

#[derive(Serialize)]
pub struct PlatformInfo {
    pub os: String,
    pub arch: String,
    pub gpu_summary: String,
    pub recommended_backend: String,
    /// Free / total space on the volume that holds user data.
    pub disk_free_bytes: u64,
    pub disk_total_bytes: u64,
    pub gpu_vendor: String,
    pub gpu_arch: String,
    pub vram_total_bytes: u64,
    pub hip_runtime_ready: bool,
    pub hardware_status: String,
    pub hardware_warning_zh: Option<String>,
    pub hardware_warning_en: Option<String>,
    pub supported_arches: Vec<String>,
}

#[derive(Serialize)]
pub struct DefaultPaths {
    pub project_root: String,
    pub model_root: String,
    pub h3_model_root: String,
    pub wearact_model_root: String,
    pub loxi_model_root: String,
    pub work_dir: String,
    pub engine_path: String,
    pub h3_engine_path: String,
    pub wearact_engine_path: String,
    pub loxi_engine_path: String,
    pub image_path: String,
}

#[derive(Serialize)]
pub struct BackendState {
    pub running: bool,
    pub endpoint: String,
    pub pid: Option<u32>,
}

#[derive(Deserialize)]
pub struct StartNativeArgs {
    pub engine_path: String,
    pub model_root: String,
    pub image_path: String,
    pub work_dir: String,
    pub port: Option<u16>,
    #[serde(default)]
    pub h3_engine_path: Option<String>,
    #[serde(default)]
    pub h3_model_root: Option<String>,
    #[serde(default)]
    pub wearact_engine_path: Option<String>,
    #[serde(default)]
    pub wearact_model_root: Option<String>,
    #[serde(default)]
    pub loxi_engine_path: Option<String>,
    #[serde(default)]
    pub loxi_model_root: Option<String>,
    #[serde(default)]
    pub video_engine: Option<String>,
}

#[derive(Serialize)]
pub struct ModelComponentStatus {
    pub id: String,
    pub name: String,
    pub category: String,
    pub rel_path: String,
    pub exists: bool,
    pub size_bytes: u64,
}

#[derive(Serialize)]
pub struct ModelFamilyStatus {
    pub id: String,
    pub name: String,
    pub description_zh: String,
    pub description_en: String,
    pub status: String, // "active" | "planned"
    pub ready_count: usize,
    pub total_count: usize,
    pub total_size_bytes: u64,
    pub components: Vec<ModelComponentStatus>,
}

#[derive(Serialize)]
pub struct ModelModuleStatus {
    pub id: String,
    pub name_zh: String,
    pub name_en: String,
    pub subtitle_zh: String,
    pub subtitle_en: String,
    pub families: Vec<ModelFamilyStatus>,
}

#[derive(Serialize)]
pub struct MossVoiceCatalog {
    pub ready: bool,
    pub model_exists: bool,
    pub moss_dir: String,
    pub default_voice: String,
    pub voices: Vec<VoiceInfo>,
    pub error: Option<String>,
}

#[derive(Serialize)]
pub struct CloneDraftResult {
    pub clone_id: String,
    pub frames: usize,
    pub duration_s: f64,
}

#[derive(Serialize)]
pub struct SaveCloneResult {
    pub voice: String,
    pub voices: Vec<VoiceInfo>,
}

fn dir_size(path: &Path) -> u64 {
    if !path.exists() {
        return 0;
    }
    if path.is_file() {
        return path.metadata().map(|m| m.len()).unwrap_or(0);
    }
    let mut total = 0u64;
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            total = total.saturating_add(dir_size(&entry.path()));
        }
    }
    total
}

fn find_project_root() -> PathBuf {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            candidates.push(p.to_path_buf());
        }
    }
    for start in candidates {
        let mut cur = start.as_path();
        for _ in 0..7 {
            if cur.join("apps").join("web").join("server").exists()
                || cur.join("models").join("avatar-mini-int4").exists()
            {
                return cur.to_path_buf();
            }
            if let Some(parent) = cur.parent() {
                cur = parent;
            } else {
                break;
            }
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn resolve_work_voices_dir(work_dir: &str) -> PathBuf {
    let p = PathBuf::from(work_dir.trim());
    let base = if p.as_os_str().is_empty() {
        find_project_root().join(".locavatar-work")
    } else if p.is_absolute() {
        p
    } else {
        find_project_root().join(p)
    };
    base.join("voices")
}

fn resolve_moss_dir(model_root: &str) -> PathBuf {
    let root = PathBuf::from(model_root.trim());
    let resolved = if root.is_absolute() {
        root
    } else {
        find_project_root().join(root)
    };
    // Allow pointing either at the avatar-mini-int4 model root OR directly at moss-tts-nano-onnx
    if resolved.join("MOSS-TTS-Nano-100M-ONNX").exists() {
        return resolved;
    }
    resolved.join("tts").join("moss-tts-nano-onnx")
}

fn moss_weights_ready(moss_dir: &Path) -> bool {
    let tts_dir = moss_dir.join("MOSS-TTS-Nano-100M-ONNX");
    let codec_dir = moss_dir.join("MOSS-Audio-Tokenizer-Nano-ONNX");
    tts_dir.join("browser_poc_manifest.json").is_file()
        && tts_dir.join("moss_tts_prefill.onnx").is_file()
        && tts_dir.join("moss_tts_global_shared.data").is_file()
        && codec_dir.join("moss_audio_tokenizer_decode_full.onnx").is_file()
}

#[tauri::command]
fn get_platform_info(app: tauri::AppHandle) -> PlatformInfo {
    let resource_dir = app.path().resource_dir().ok();
    let root = find_project_root();
    let hw = gpu_probe::probe_hardware(
        resource_dir.as_deref(),
        &root,
        !is_amd_package(&app),
    );
    let (disk_free_bytes, disk_total_bytes) = probe_disk();
    PlatformInfo {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        gpu_summary: hw.gpu_summary,
        recommended_backend: hw.recommended_backend,
        disk_free_bytes,
        disk_total_bytes,
        gpu_vendor: hw.gpu_vendor,
        gpu_arch: hw.gpu_arch,
        vram_total_bytes: hw.vram_total_bytes,
        hip_runtime_ready: hw.hip_runtime_ready,
        hardware_status: hw.hardware_status,
        hardware_warning_zh: hw.hardware_warning_zh,
        hardware_warning_en: hw.hardware_warning_en,
        supported_arches: hw.supported_arches,
    }
}

/// Free / total bytes on the volume holding the user data directory.
fn probe_disk() -> (u64, u64) {
    #[cfg(target_os = "windows")]
    {
        let out = Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "$d=Get-PSDrive C; '{0} {1}' -f $d.Free,$d.Used",
            ])
            .output();
        if let Ok(out) = out {
            let text = String::from_utf8_lossy(&out.stdout);
            let mut parts = text.split_whitespace();
            if let (Some(free), Some(used)) = (parts.next(), parts.next()) {
                if let (Ok(free), Ok(used)) = (free.parse::<u64>(), used.parse::<u64>()) {
                    return (free, free.saturating_add(used));
                }
            }
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let probe_path = if cfg!(target_os = "macos") && Path::new("/Volumes/BANQ").is_dir() {
            "/Volumes/BANQ"
        } else {
            "/"
        };
        if let Ok(out) = Command::new("df").args(["-k", probe_path]).output() {
            let text = String::from_utf8_lossy(&out.stdout);
            if let Some(line) = text.lines().nth(1) {
                let cols: Vec<&str> = line.split_whitespace().collect();
                if cols.len() >= 4 {
                    let total = cols[1].parse::<u64>().unwrap_or(0) * 1024;
                    let avail = cols[3].parse::<u64>().unwrap_or(0) * 1024;
                    return (avail, total);
                }
            }
        }
    }
    (0, 0)
}

/// Runtime-owned data directory (`%APPDATA%\LocAvatar` on Windows).
fn isolated_data_root() -> Option<PathBuf> {
    std::env::var_os("LOCAVATAR_DATA_ROOT").map(PathBuf::from)
}

/// App-owned storage; a process launcher may select a separate existing data tree.
fn app_data_dir(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    let base = app.path().data_dir().map_err(|e| e.to_string())?;
    let default = base.join(if is_nvidia_package(app) {
        "LocAvatar NVIDIA"
    } else if is_amd_package(app) {
        "LocAvatar AMD"
    } else {
        "LocAvatar"
    });
    desktop_paths::data_root(default, isolated_data_root().as_deref())
}

fn is_nvidia_package(app: &tauri::AppHandle) -> bool {
    app.config().identifier == "app.locraft.locavatar.nvidia"
}

fn is_amd_package(app: &tauri::AppHandle) -> bool {
    app.config().identifier == "app.locraft.locavatar.amd"
}

fn selected_model_root(
    app: &tauri::AppHandle,
    requested: Option<&str>,
) -> Result<desktop_paths::ModelRoot, String> {
    // Validate a supplied data scope even when the launcher sets both variables.
    let data = app_data_dir(app)?;
    let managed = match std::env::var_os("LOCAVATAR_MODEL_ROOT").filter(|p| !p.is_empty()) {
        Some(path) => desktop_paths::data_root(data.join("models"), Some(Path::new(&path)))
            .map_err(|_| "LOCAVATAR_MODEL_ROOT must be an existing absolute local directory")?,
        None => {
            #[cfg(target_os = "macos")]
            {
                for mac_s3 in [
                    PathBuf::from("/Volumes/BANQ/Workspace/locraft/model-release-20261120/Vidu-S3"),
                    PathBuf::from("/Volumes/BANQ/Workspace/locraft/models/Vidu-S3"),
                    PathBuf::from("/Users/amadeuzou/Workspace/locraft/models/Vidu-S3"),
                ] {
                    if isolated_data_root().is_none() && mac_s3.is_dir() {
                        return desktop_paths::model_root(
                            mac_s3,
                            requested.map(str::trim).filter(|p| !p.is_empty()).map(Path::new),
                            false,
                        );
                    }
                }
            }
            let default_dir = data.join("models");
            let repo_models = find_project_root().join("models").join("avatar-mini-int4");
            if isolated_data_root().is_none()
                && !default_dir.join("avatar-mini-int4.json").is_file()
                && repo_models.join("avatar-mini-int4.json").is_file()
            {
                repo_models
            } else {
                default_dir
            }
        }
    };
    desktop_paths::model_root(
        managed,
        requested.map(str::trim).filter(|p| !p.is_empty()).map(Path::new),
        isolated_data_root().is_some(),
    )
}

fn manifest_path_for(app: &tauri::AppHandle, filename: &str) -> Result<PathBuf, String> {
    if let Ok(dir) = app.path().resource_dir() {
        for candidate in [
            dir.join("resources").join(filename),
            dir.join(filename),
        ] {
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    let dev = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("resources")
        .join(filename);
    if dev.is_file() {
        return Ok(dev);
    }
    Err(format!("model manifest not found: {filename}"))
}

fn load_manifest_prefer_macos_mlx(app: &tauri::AppHandle, macos_file: &str, fallback_file: &str) -> Result<models::Manifest, String> {
    #[cfg(target_os = "macos")]
    {
        if let Ok(path) = manifest_path_for(app, macos_file) {
            return models::Manifest::load(&path);
        }
    }
    let _ = macos_file;
    models::Manifest::load(&manifest_path_for(app, fallback_file)?)
}

fn load_manifest(app: &tauri::AppHandle) -> Result<models::Manifest, String> {
    load_manifest_prefer_macos_mlx(app, models::MACOS_MLX_MANIFEST_FILE, models::MANIFEST_FILE)
}

fn load_h3_manifest(app: &tauri::AppHandle) -> Result<models::Manifest, String> {
    load_manifest_prefer_macos_mlx(app, models::MACOS_MLX_H3_MANIFEST_FILE, models::H3_MANIFEST_FILE)
}

fn load_wearact_manifest(app: &tauri::AppHandle) -> Result<models::Manifest, String> {
    load_manifest_prefer_macos_mlx(app, models::MACOS_MLX_WEARACT_MANIFEST_FILE, models::WEARACT_MANIFEST_FILE)
}

fn load_loxi_manifest(app: &tauri::AppHandle) -> Result<models::Manifest, String> {
    load_manifest_prefer_macos_mlx(app, models::MACOS_MLX_LOXI_MANIFEST_FILE, models::LOXI_MANIFEST_FILE)
}

fn load_wearact_manifest(app: &tauri::AppHandle) -> Result<models::Manifest, String> {
    models::Manifest::load(&manifest_path_for(app, models::WEARACT_MANIFEST_FILE)?)
}

fn load_loxi_manifest(app: &tauri::AppHandle) -> Result<models::Manifest, String> {
    models::Manifest::load(&manifest_path_for(app, models::LOXI_MANIFEST_FILE)?)
}

struct ModelsState {
    cancel: Arc<AtomicBool>,
    h3_cancel: Arc<AtomicBool>,
    wearact_cancel: Arc<AtomicBool>,
    loxi_cancel: Arc<AtomicBool>,
}

#[tauri::command]
fn models_manifest(app: tauri::AppHandle) -> Result<models::Manifest, String> {
    load_manifest(&app)
}

#[tauri::command]
fn h3_models_manifest(app: tauri::AppHandle) -> Result<models::Manifest, String> {
    load_h3_manifest(&app)
}

#[cfg(target_os = "macos")]
fn macos_swift_mlx_binary(app: &tauri::AppHandle, root: &Path) -> Option<PathBuf> {
    if let Ok(resources) = app.path().resource_dir() {
        for candidate in [
            resources.join("resources").join("macos-mlx").join("locavatar-mlx"),
            resources.join("macos-mlx").join("locavatar-mlx"),
            resources.join("engine").join("locavatar-mlx"),
        ] {
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    for candidate in [
        root.join("build-swift-mlx").join("bin").join("locavatar-mlx"),
        root.join("engines")
            .join("swift-mlx")
            .join(".build")
            .join("arm64-apple-macosx")
            .join("release")
            .join("locavatar-mlx"),
    ] {
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn h3_engine_binary_path(app: &tauri::AppHandle, root: &Path) -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        if let Some(swift_bin) = macos_swift_mlx_binary(app, root) {
            return swift_bin;
        }
        return root.join("build-swift-mlx").join("bin").join("locavatar-mlx");
    }
    #[cfg(not(target_os = "macos"))]
    {
        let executable = if cfg!(target_os = "windows") {
            "h3_stream_daemon.exe"
        } else {
            "h3_stream_daemon"
        };
        if let Ok(resources) = app.path().resource_dir() {
            for candidate in [
                resources.join("resources").join("win-amd").join(executable),
                resources.join("resources").join("win-nvidia").join(executable),
                resources.join("engine").join(executable),
            ] {
                if candidate.is_file() {
                    return candidate;
                }
            }
        }
        for candidate in [
            root.join("build").join("windows-amd").join("bin").join(executable),
            root.join("build-win").join("bin").join(executable),
            root.join("build-sm120-h3").join("bin").join(executable),
            root.join("build-sm89-h3").join("bin").join(executable),
            root.join("build").join("bin").join(executable),
            root.join("build").join(executable),
        ] {
            if candidate.is_file() {
                return candidate;
            }
        }
        root.join(if cfg!(target_os = "windows") { "build/windows-amd" } else { "build" })
            .join("bin")
            .join(executable)
    }
}

fn h3_worker_script_path(app: &tauri::AppHandle, root: &Path) -> Option<PathBuf> {
    if let Ok(resources) = app.path().resource_dir() {
        for candidate in [
            resources.join("resources").join("win-amd").join("h3_live_worker.py"),
            resources.join("engine").join("h3_live_worker.py"),
        ] {
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    let amd_script = root
        .join("engines")
        .join("amd")
        .join("h3")
        .join("scripts")
        .join("h3_live_worker.py");
    let nv_script = root
        .join("engines")
        .join("nvidia")
        .join("h3")
        .join("scripts")
        .join("h3_live_worker.py");
    let has_amd_bin = root
        .join("build")
        .join("windows-amd")
        .join("bin")
        .join(if cfg!(target_os = "windows") { "h3_stream_daemon.exe" } else { "h3_stream_daemon" })
        .is_file();
    if has_amd_bin && amd_script.is_file() {
        return Some(amd_script);
    }
    if nv_script.is_file() {
        return Some(nv_script);
    }
    if amd_script.is_file() {
        return Some(amd_script);
    }
    None
}

fn wearact_engine_binary_path(app: &tauri::AppHandle, root: &Path) -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        if let Some(swift_bin) = macos_swift_mlx_binary(app, root) {
            return swift_bin;
        }
        return root.join("build-swift-mlx").join("bin").join("locavatar-mlx");
    }
    #[cfg(not(target_os = "macos"))]
    {
        let executable = if cfg!(target_os = "windows") { "wearact_native.exe" } else { "wearact_native" };
        if let Ok(resources) = app.path().resource_dir() {
            let candidates = if is_amd_package(app) {
                [
                    resources.join("resources").join("win-amd").join(executable),
                    resources.join("resources").join("win-nvidia").join(executable),
                    resources.join("engine").join(executable),
                ]
            } else {
                [
                    resources.join("resources").join("win-nvidia").join(executable),
                    resources.join("resources").join("win-amd").join(executable),
                    resources.join("engine").join(executable),
                ]
            };
            for candidate in candidates {
                if candidate.is_file() {
                    return candidate;
                }
            }
        }
        for candidate in [
            root.join("build-win").join("bin").join(executable),
            root.join("build").join("windows-amd").join("bin").join(executable),
            root.join("build-wearact").join("bin").join(executable),
            root.join("build").join("bin").join(executable),
        ] {
            if candidate.is_file() {
                return candidate;
            }
        }
        root.join("build-win").join("bin").join(executable)
    }
}

fn loxi_engine_binary_path(app: &tauri::AppHandle, root: &Path) -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        if let Some(swift_bin) = macos_swift_mlx_binary(app, root) {
            return swift_bin;
        }
        return root.join("build-swift-mlx").join("bin").join("locavatar-mlx");
    }
    #[cfg(not(target_os = "macos"))]
    {
        let executable = if cfg!(target_os = "windows") { "loxi_native.exe" } else { "loxi_native" };
        if let Ok(resources) = app.path().resource_dir() {
            let candidates = if is_amd_package(app) {
                [
                    resources.join("resources").join("win-amd").join(executable),
                    resources.join("resources").join("win-nvidia").join(executable),
                    resources.join("engine").join(executable),
                ]
            } else {
                [
                    resources.join("resources").join("win-nvidia").join(executable),
                    resources.join("resources").join("win-amd").join(executable),
                    resources.join("engine").join(executable),
                ]
            };
            for candidate in candidates {
                if candidate.is_file() {
                    return candidate;
                }
            }
        }
        for candidate in [
            root.join("build-win").join("bin").join(executable),
            root.join("build").join("windows-amd").join("bin").join(executable),
            root.join("build-loxi").join("bin").join(executable),
            root.join("build").join("bin").join(executable),
        ] {
            if candidate.is_file() {
                return candidate;
            }
        }
        root.join("build-win").join("bin").join(executable)
    }
}

fn nanovsr_binary_path(app: &tauri::AppHandle, root: &Path) -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        if let Some(swift_bin) = macos_swift_mlx_binary(app, root) {
            return swift_bin;
        }
        return root.join("build-swift-mlx").join("bin").join("locavatar-mlx");
    }
    #[cfg(not(target_os = "macos"))]
    {
        let executable = if cfg!(target_os = "windows") { "nanovsr_upscale.exe" } else { "nanovsr_upscale" };
        if let Ok(resources) = app.path().resource_dir() {
            let candidates = if is_amd_package(app) {
                [
                    resources.join("resources").join("win-amd").join(executable),
                    resources.join("resources").join("win-nvidia").join(executable),
                    resources.join("engine").join(executable),
                ]
            } else {
                [
                    resources.join("resources").join("win-nvidia").join(executable),
                    resources.join("resources").join("win-amd").join(executable),
                    resources.join("engine").join(executable),
                ]
            };
            for candidate in candidates {
                if candidate.is_file() {
                    return candidate;
                }
            }
        }
        for candidate in [
            root.join("build-win").join("bin").join(executable),
            root.join("build").join("windows-amd").join("bin").join(executable),
            root.join("build").join("bin").join(executable),
        ] {
            if candidate.is_file() {
                return candidate;
            }
        }
        root.join("build-win").join("bin").join(executable)
    }
}

fn resolve_wearact_model_root(
    app: &tauri::AppHandle,
    model_root: Option<&str>,
    wearact_model_root: Option<&str>,
) -> Result<PathBuf, String> {
    if let Some(explicit) = wearact_model_root.map(str::trim).filter(|s| !s.is_empty()) {
        let p = PathBuf::from(explicit);
        return Ok(if p.is_absolute() { p } else { find_project_root().join(p) });
    }
    if let Some(env_dir) = std::env::var_os("LOCAVATAR_WEARACT_MODELS").filter(|s| !s.is_empty()) {
        let p = PathBuf::from(env_dir);
        if p.is_absolute() {
            return Ok(p);
        }
    }
    let project_dir = find_project_root().join("models").join("wearact-480p-fp8");
    if project_dir.is_dir() {
        return Ok(project_dir);
    }
    let base = match model_root.map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => {
            let p = PathBuf::from(raw);
            if p.is_absolute() { p } else { find_project_root().join(p) }
        }
        None => selected_model_root(app, None)?.path,
    };
    Ok(base.join("wearact-480p-fp8"))
}

fn resolve_loxi_model_root(
    app: &tauri::AppHandle,
    model_root: Option<&str>,
    loxi_model_root: Option<&str>,
) -> Result<PathBuf, String> {
    if let Some(explicit) = loxi_model_root.map(str::trim).filter(|s| !s.is_empty()) {
        let p = PathBuf::from(explicit);
        return Ok(if p.is_absolute() { p } else { find_project_root().join(p) });
    }
    if let Some(env_dir) = std::env::var_os("LOCAVATAR_LOXI_MODELS").filter(|s| !s.is_empty()) {
        let p = PathBuf::from(env_dir);
        if p.is_absolute() {
            return Ok(p);
        }
    }
    let project_dir = find_project_root().join("models").join("Loxi-Edit-FP8");
    if project_dir.is_dir() {
        return Ok(project_dir);
    }
    let base = match model_root.map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => {
            let p = PathBuf::from(raw);
            if p.is_absolute() { p } else { find_project_root().join(p) }
        }
        None => selected_model_root(app, None)?.path,
    };
    Ok(base.join("Loxi-Edit-FP8"))
}

fn resolve_wearact_model_root(
    app: &tauri::AppHandle,
    model_root: Option<&str>,
    wearact_model_root: Option<&str>,
) -> Result<PathBuf, String> {
    if let Some(explicit) = wearact_model_root.map(str::trim).filter(|s| !s.is_empty()) {
        let p = PathBuf::from(explicit);
        return Ok(if p.is_absolute() { p } else { find_project_root().join(p) });
    }
    if let Some(env_dir) = std::env::var_os("LOCAVATAR_WEARACT_MODELS").filter(|s| !s.is_empty()) {
        let p = PathBuf::from(env_dir);
        if p.is_absolute() {
            return Ok(p);
        }
    }
    #[cfg(target_os = "macos")]
    {
        for mac_wa in [
            PathBuf::from("/Volumes/BANQ/Workspace/locraft/models/WearAct-480p"),
            PathBuf::from("/Volumes/BANQ/Workspace/locraft/models/wearact-480p-fp8"),
        ] {
            if mac_wa.is_dir() {
                return Ok(mac_wa);
            }
        }
        if Path::new("/Volumes/BANQ/Workspace/locraft").is_dir() {
            return Ok(PathBuf::from("/Volumes/BANQ/Workspace/locraft/models/WearAct-480p"));
        }
    }
    let project_dir = find_project_root().join("models").join("wearact-480p-fp8");
    if project_dir.is_dir() {
        return Ok(project_dir);
    }
    #[cfg(target_os = "macos")]
    {
        for mac_h3 in [
            PathBuf::from("/Volumes/BANQ/Workspace/locraft/models/H3-Realita"),
            PathBuf::from("/Users/amadeuzou/Workspace/locraft/models/MiniMax-H3"),
        ] {
            if mac_h3.is_dir() && models::h3_core_ready(&mac_h3) {
                return Ok(mac_h3);
            }
        }
        if Path::new("/Volumes/BANQ/Workspace/locraft").is_dir() {
            return Ok(PathBuf::from("/Volumes/BANQ/Workspace/locraft/models/H3-Realita"));
        }
    }
    let base = match model_root.map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => {
            let p = PathBuf::from(raw);
            if p.is_absolute() { p } else { find_project_root().join(p) }
        }
        None => selected_model_root(app, None)?.path,
    };
    Ok(base.join("wearact-480p-fp8"))
}

fn resolve_loxi_model_root(
    app: &tauri::AppHandle,
    model_root: Option<&str>,
    loxi_model_root: Option<&str>,
) -> Result<PathBuf, String> {
    if let Some(explicit) = loxi_model_root.map(str::trim).filter(|s| !s.is_empty()) {
        let p = PathBuf::from(explicit);
        return Ok(if p.is_absolute() { p } else { find_project_root().join(p) });
    }
    if let Some(env_dir) = std::env::var_os("LOCAVATAR_LOXI_MODELS").filter(|s| !s.is_empty()) {
        let p = PathBuf::from(env_dir);
        if p.is_absolute() {
            return Ok(p);
        }
    }
    #[cfg(target_os = "macos")]
    {
        for mac_lx in [
            PathBuf::from("/Volumes/BANQ/Workspace/locraft/models/Loxi-Edit"),
            PathBuf::from("/Volumes/BANQ/Workspace/locraft/models/Loxi-Edit-FP8"),
        ] {
            if mac_lx.is_dir() {
                return Ok(mac_lx);
            }
        }
        if Path::new("/Volumes/BANQ/Workspace/locraft").is_dir() {
            return Ok(PathBuf::from("/Volumes/BANQ/Workspace/locraft/models/Loxi-Edit"));
        }
    }
    let project_dir = find_project_root().join("models").join("Loxi-Edit-FP8");
    if project_dir.is_dir() {
        return Ok(project_dir);
    }
    #[cfg(target_os = "macos")]
    {
        for mac_h3 in [
            PathBuf::from("/Volumes/BANQ/Workspace/locraft/models/H3-Realita"),
            PathBuf::from("/Users/amadeuzou/Workspace/locraft/models/MiniMax-H3"),
        ] {
            if mac_h3.is_dir() && models::h3_core_ready(&mac_h3) {
                return Ok(mac_h3);
            }
        }
        if Path::new("/Volumes/BANQ/Workspace/locraft").is_dir() {
            return Ok(PathBuf::from("/Volumes/BANQ/Workspace/locraft/models/H3-Realita"));
        }
    }
    let base = match model_root.map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => {
            let p = PathBuf::from(raw);
            if p.is_absolute() { p } else { find_project_root().join(p) }
        }
        None => selected_model_root(app, None)?.path,
    };
    Ok(base.join("Loxi-Edit-FP8"))
}

fn resolve_h3_model_root(
    app: &tauri::AppHandle,
    model_root: Option<&str>,
    h3_model_root: Option<&str>,
) -> Result<PathBuf, String> {
    if let Some(explicit) = h3_model_root.map(str::trim).filter(|s| !s.is_empty()) {
        let p = PathBuf::from(explicit);
        return Ok(if p.is_absolute() {
            p
        } else {
            find_project_root().join(p)
        });
    }
    if let Some(env_dir) = std::env::var_os("LOCAVATAR_H3_MODELS").filter(|s| !s.is_empty()) {
        let p = PathBuf::from(env_dir);
        if p.is_absolute() {
            return Ok(p);
        }
    }
    #[cfg(target_os = "macos")]
    {
        for mac_h3 in [
            PathBuf::from("/Volumes/BANQ/Workspace/locraft/models/H3-Realita"),
            PathBuf::from("/Users/amadeuzou/Workspace/locraft/models/MiniMax-H3"),
        ] {
            if mac_h3.is_dir() && models::h3_core_ready(&mac_h3) {
                return Ok(mac_h3);
            }
        }
        if Path::new("/Volumes/BANQ/Workspace/locraft").is_dir() {
            return Ok(PathBuf::from("/Volumes/BANQ/Workspace/locraft/models/H3-Realita"));
        }
    }
    let base = match model_root.map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => {
            let p = PathBuf::from(raw);
            if p.is_absolute() {
                p
            } else {
                find_project_root().join(p)
            }
        }
        None => selected_model_root(app, None)?.path,
    };
    let nested = base.join("h3");
    if nested.is_dir() && models::h3_core_ready(&nested) {
        return Ok(nested);
    }
    for project_h3 in [
        find_project_root().join("models").join("SenseNova-Realita-V1.0-Comfyui"),
        find_project_root().join("models").join("h3-realtime"),
    ] {
        if project_h3.is_dir() {
            return Ok(project_h3);
        }
    }
    Ok(nested)
}

/// Use the same engine resolution for provisioning and for backend launch.
fn engine_binary_path(app: &tauri::AppHandle, root: &Path) -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        if let Some(swift_bin) = macos_swift_mlx_binary(app, root) {
            return swift_bin;
        }
        return root.join("build-swift-mlx").join("bin").join("locavatar-mlx");
    }

    #[cfg(not(target_os = "macos"))]
    {
        if is_nvidia_package(app) {
            return app
                .path()
                .resource_dir()
                .unwrap_or_else(|_| root.join(".locavatar"))
                .join("resources")
                .join("win-nvidia")
                .join("vidu_generate.exe");
        }

        let executable = if cfg!(target_os = "windows") { "vidu_generate.exe" } else { "vidu_generate" };
        if let Ok(resources) = app.path().resource_dir() {
            for bundled in [
                resources.join("resources").join("win-amd").join(executable),
                resources.join("engine").join(executable),
            ] {
                if bundled.is_file() {
                    return bundled;
                }
            }
        }

        if cfg!(target_os = "windows") {
            let amd_native = root.join("build").join("windows-amd").join("bin");
            if amd_native.join(executable).is_file() {
                return amd_native.join(executable);
            }
            let native = root.join("build-win").join("bin");
            if native.join(executable).is_file()
                && native.join("vidu_worker.dll").is_file()
                && native.join("vidu-tokenizer.exe").is_file()
            {
                return native.join(executable);
            }
            return root.join("build").join(executable);
        }

        let built = root.join("build").join(executable);
        if built.is_file() {
            built
        } else {
            root.join("build-sm75").join(executable)
        }
    }
}

#[tauri::command]
fn models_status(
    app: tauri::AppHandle,
    model_root: Option<String>,
) -> Result<models::StatusReport, String> {
    let manifest = load_manifest(&app)?;
    let selection = selected_model_root(&app, model_root.as_deref())?;
    let mut report = models::status(&manifest, &selection.path);
    // On macOS MLX, recognize local folded MLX Q4/Q8 Vidu-S3 layout as ready for `core_video`.
    if models::vidu_s3_mlx_core_ready(&selection.path) {
        let mlx_bytes = dir_size(&selection.path.join("avatar-mini"))
            + dir_size(&selection.path.join("refiner"))
            + dir_size(&selection.path.join("local"))
            + dir_size(&selection.path.join("lightvae"))
            + dir_size(&selection.path.join("audio_vae"));
        if let Some(cv) = report.components.iter_mut().find(|c| c.id == "core_video") {
            if !cv.ready {
                cv.label = "Video core · MLX Q4/Q8 (Apple Silicon)".to_string();
                cv.size_bytes = mlx_bytes.max(1);
                cv.present_bytes = mlx_bytes.max(1);
                cv.files_done = cv.files_total;
                cv.ready = true;
            }
        }
        report.ready = report.components.iter().filter(|c| c.required).all(|c| c.ready);
        report.present_bytes = report.components.iter().map(|c| c.present_bytes).sum();
        report.total_bytes = report.components.iter().map(|c| c.size_bytes).sum();
    }
    report.can_download = selection.can_download;
    report.engine_available = engine_binary_path(&app, &find_project_root()).is_file();
    Ok(report)
}

#[tauri::command]
async fn models_download(
    app: tauri::AppHandle,
    state: State<'_, ModelsState>,
    components: Vec<String>,
    model_root: Option<String>,
) -> Result<(), String> {
    let selection = selected_model_root(&app, model_root.as_deref())?;
    if !selection.can_download {
        return Err("This model directory is read-only in the app. Add the missing files yourself, or switch to the app's default model directory to download.".into());
    }
    let root = selection.path;
    let manifest = load_manifest(&app)?;
    let client = models::http_client()?;
    state.cancel.store(false, Ordering::Relaxed);
    let cancel = state.cancel.clone();
    let handle = app.clone();
    tauri::async_runtime::spawn(async move {
        let result = models::download(&client, &manifest, &components, &root, cancel, |p| {
            let _ = handle.emit("models:progress", &p);
        })
        .await;
        let _ = handle.emit(
            "models:finished",
            serde_json::json!({ "ok": result.is_ok(), "error": result.err() }),
        );
    });
    Ok(())
}

#[tauri::command]
fn models_cancel(state: State<'_, ModelsState>) -> Result<(), String> {
    state.cancel.store(true, Ordering::Relaxed);
    Ok(())
}

#[tauri::command]
fn h3_models_status(
    app: tauri::AppHandle,
    model_root: Option<String>,
    h3_model_root: Option<String>,
) -> Result<models::StatusReport, String> {
    let manifest = load_h3_manifest(&app)?;
    let root = resolve_h3_model_root(&app, model_root.as_deref(), h3_model_root.as_deref())?;
    let mut report = models::status(&manifest, &root);
    let mut patched = false;

    // Support macOS MLX Q4/Q8 Realita H3 DiT alongside NVFP4.
    for dit_rel in [
        "diffusion_models/minimax_h3_sensenova_realita_v1_mlx_int4.safetensors",
        "diffusion_models/minimax_h3_sensenova_realita_v1_mlx_int8.safetensors",
    ] {
        let p = root.join(dit_rel);
        if p.is_file() {
            if let Some(dit) = report.components.iter_mut().find(|c| c.id == "h3_dit_nvfp4") {
                if !dit.ready {
                    let sz = p.metadata().map(|m| m.len()).unwrap_or(0);
                    dit.label = "Realita H3 DiT · MLX Q4/Q8 (Apple Silicon)".to_string();
                    dit.size_bytes = sz;
                    dit.present_bytes = sz;
                    dit.files_done = dit.files_total;
                    dit.ready = true;
                    patched = true;
                }
            }
            break;
        }
    }

    // Support local MLX INT4 & AMD INT8 Qwen3-VL text encoder variants alongside NVFP4.
    let tok_json = root.join("tokenizer").join("tokenizer.json");
    for te_rel in [
        "text_encoders/qwen3vl_32b_minimax_h3_mlx_int4.safetensors",
        "text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors",
        "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
    ] {
        let te_p = root.join(te_rel);
        if te_p.is_file() && tok_json.is_file() {
            if let Some(te) = report.components.iter_mut().find(|c| c.id == "h3_text_encoder") {
                if !te.ready {
                    let sz = te_p.metadata().map(|m| m.len()).unwrap_or(0)
                        + tok_json.metadata().map(|m| m.len()).unwrap_or(0);
                    te.size_bytes = sz;
                    te.present_bytes = sz;
                    te.files_done = te.files_total;
                    te.ready = true;
                    patched = true;
                }
            }
            break;
        }
    }

    // Support macOS MLX H3 VAE core layout (minimax_h3_video_vae_fast8_bf16 + audio_vae_bf16).
    let cond_vae = root.join("vae/minimax_h3_video_vae_fp16.safetensors");
    let fast8_mlx = root.join("vae/minimax_h3_video_vae_fast8_bf16.safetensors");
    let audio_bf16 = root.join("vae/minimax_h3_audio_vae_bf16.safetensors");
    if cond_vae.is_file() && fast8_mlx.is_file() && audio_bf16.is_file() {
        if let Some(vc) = report.components.iter_mut().find(|c| c.id == "h3_vae_core") {
            if !vc.ready {
                let sz = cond_vae.metadata().map(|m| m.len()).unwrap_or(0)
                    + fast8_mlx.metadata().map(|m| m.len()).unwrap_or(0)
                    + audio_bf16.metadata().map(|m| m.len()).unwrap_or(0);
                vc.size_bytes = sz;
                vc.present_bytes = sz;
                vc.files_done = vc.files_total;
                vc.ready = true;
                patched = true;
            }
        }
    }

    if patched {
        report.ready = report.components.iter().filter(|c| c.required).all(|c| c.ready);
        report.present_bytes = report.components.iter().map(|c| c.present_bytes).sum();
        report.total_bytes = report.components.iter().map(|c| c.size_bytes).sum();
    }
    report.can_download = isolated_data_root().is_none();
    let project_root = find_project_root();
    report.engine_available = h3_engine_binary_path(&app, &project_root).is_file();
    Ok(report)
}

#[tauri::command]
async fn h3_models_download(
    app: tauri::AppHandle,
    state: State<'_, ModelsState>,
    components: Vec<String>,
    model_root: Option<String>,
    h3_model_root: Option<String>,
) -> Result<(), String> {
    if isolated_data_root().is_some() {
        return Err("Downloads are disabled in isolated test mode.".into());
    }
    let root = resolve_h3_model_root(&app, model_root.as_deref(), h3_model_root.as_deref())?;
    let manifest = load_h3_manifest(&app)?;
    let client = models::http_client()?;
    state.h3_cancel.store(false, Ordering::Relaxed);
    let cancel = state.h3_cancel.clone();
    let handle = app.clone();
    let opts = models::DownloadOptions {
        force_small_redownload: false,
        ..models::DownloadOptions::default()
    };
    tauri::async_runtime::spawn(async move {
        let result = models::download_with(&client, &manifest, &components, &root, cancel, &opts, |p| {
            let _ = handle.emit("h3-models:progress", &p);
        })
        .await;
        let _ = handle.emit(
            "h3-models:finished",
            serde_json::json!({ "ok": result.is_ok(), "error": result.err() }),
        );
    });
    Ok(())
}

#[tauri::command]
fn h3_models_cancel(state: State<'_, ModelsState>) -> Result<(), String> {
    state.h3_cancel.store(true, Ordering::Relaxed);
    Ok(())
}

#[tauri::command]
fn wearact_models_status(
    app: tauri::AppHandle,
    model_root: Option<String>,
    wearact_model_root: Option<String>,
) -> Result<models::StatusReport, String> {
    let manifest = load_wearact_manifest(&app)?;
    let root = resolve_wearact_model_root(&app, model_root.as_deref(), wearact_model_root.as_deref())?;
    let mut report = models::status(&manifest, &root);
    if models::wearact_core_ready(&root) {
        if let Some(c) = report.components.iter_mut().find(|c| c.id == "wearact_core") {
            if !c.ready {
                let sz = dir_size(&root);
                c.size_bytes = sz;
                c.present_bytes = sz;
                c.files_done = c.files_total;
                c.ready = true;
            }
        }
        report.ready = true;
        report.present_bytes = report.components.iter().map(|c| c.present_bytes).sum();
        report.total_bytes = report.components.iter().map(|c| c.size_bytes).sum();
    }
    report.can_download = isolated_data_root().is_none();
    report.engine_available = wearact_engine_binary_path(&app, &find_project_root()).is_file();
    Ok(report)
}

#[tauri::command]
async fn wearact_models_download(
    app: tauri::AppHandle,
    state: State<'_, ModelsState>,
    components: Vec<String>,
    model_root: Option<String>,
    wearact_model_root: Option<String>,
) -> Result<(), String> {
    if isolated_data_root().is_some() {
        return Err("Downloads are disabled in isolated test mode.".into());
    }
    let root = resolve_wearact_model_root(&app, model_root.as_deref(), wearact_model_root.as_deref())?;
    let manifest = load_wearact_manifest(&app)?;
    let client = models::http_client()?;
    state.wearact_cancel.store(false, Ordering::Relaxed);
    let cancel = state.wearact_cancel.clone();
    let handle = app.clone();
    let opts = models::DownloadOptions {
        force_small_redownload: false,
        ..models::DownloadOptions::default()
    };
    tauri::async_runtime::spawn(async move {
        let result = models::download_with(&client, &manifest, &components, &root, cancel, &opts, |p| {
            let _ = handle.emit("wearact-models:progress", &p);
        })
        .await;
        let _ = handle.emit(
            "wearact-models:finished",
            serde_json::json!({ "ok": result.is_ok(), "error": result.err() }),
        );
    });
    Ok(())
}

#[tauri::command]
fn wearact_models_cancel(state: State<'_, ModelsState>) -> Result<(), String> {
    state.wearact_cancel.store(true, Ordering::Relaxed);
    Ok(())
}

#[tauri::command]
fn loxi_models_status(
    app: tauri::AppHandle,
    model_root: Option<String>,
    loxi_model_root: Option<String>,
) -> Result<models::StatusReport, String> {
    let manifest = load_loxi_manifest(&app)?;
    let root = resolve_loxi_model_root(&app, model_root.as_deref(), loxi_model_root.as_deref())?;
    let mut report = models::status(&manifest, &root);
    if models::loxi_core_ready(&root) {
        if let Some(c) = report.components.iter_mut().find(|c| c.id == "loxi_core") {
            if !c.ready {
                let sz = dir_size(&root);
                c.size_bytes = sz;
                c.present_bytes = sz;
                c.files_done = c.files_total;
                c.ready = true;
            }
        }
        report.ready = true;
        report.present_bytes = report.components.iter().map(|c| c.present_bytes).sum();
        report.total_bytes = report.components.iter().map(|c| c.size_bytes).sum();
    }
    report.can_download = isolated_data_root().is_none();
    report.engine_available = loxi_engine_binary_path(&app, &find_project_root()).is_file();
    Ok(report)
}

#[tauri::command]
async fn loxi_models_download(
    app: tauri::AppHandle,
    state: State<'_, ModelsState>,
    components: Vec<String>,
    model_root: Option<String>,
    loxi_model_root: Option<String>,
) -> Result<(), String> {
    if isolated_data_root().is_some() {
        return Err("Downloads are disabled in isolated test mode.".into());
    }
    let root = resolve_loxi_model_root(&app, model_root.as_deref(), loxi_model_root.as_deref())?;
    let manifest = load_loxi_manifest(&app)?;
    let client = models::http_client()?;
    state.loxi_cancel.store(false, Ordering::Relaxed);
    let cancel = state.loxi_cancel.clone();
    let handle = app.clone();
    let opts = models::DownloadOptions {
        force_small_redownload: false,
        ..models::DownloadOptions::default()
    };
    tauri::async_runtime::spawn(async move {
        let result = models::download_with(&client, &manifest, &components, &root, cancel, &opts, |p| {
            let _ = handle.emit("loxi-models:progress", &p);
        })
        .await;
        let _ = handle.emit(
            "loxi-models:finished",
            serde_json::json!({ "ok": result.is_ok(), "error": result.err() }),
        );
    });
    Ok(())
}

#[tauri::command]
fn loxi_models_cancel(state: State<'_, ModelsState>) -> Result<(), String> {
    state.loxi_cancel.store(true, Ordering::Relaxed);
    Ok(())
}

#[tauri::command]
fn delete_model_component(
    app: tauri::AppHandle,
    manifest_kind: String,
    component_id: String,
    model_root: Option<String>,
    h3_model_root: Option<String>,
    wearact_model_root: Option<String>,
    loxi_model_root: Option<String>,
) -> Result<usize, String> {
    if isolated_data_root().is_some() {
        return Err("Model deletion is disabled in isolated test mode.".into());
    }
    if manifest_kind == "h3" {
        let manifest = load_h3_manifest(&app)?;
        let root = resolve_h3_model_root(&app, model_root.as_deref(), h3_model_root.as_deref())?;
        return models::delete_component(&manifest, &component_id, &root);
    }
    if manifest_kind == "wearact" {
        let manifest = load_wearact_manifest(&app)?;
        let root = resolve_wearact_model_root(&app, model_root.as_deref(), wearact_model_root.as_deref())?;
        return models::delete_component(&manifest, &component_id, &root);
    }
    if manifest_kind == "loxi" {
        let manifest = load_loxi_manifest(&app)?;
        let root = resolve_loxi_model_root(&app, model_root.as_deref(), loxi_model_root.as_deref())?;
        return models::delete_component(&manifest, &component_id, &root);
    }
    let manifest = load_manifest(&app)?;
    let selection = selected_model_root(&app, model_root.as_deref())?;
    models::delete_component(&manifest, &component_id, &selection.path)
}

#[tauri::command]
fn get_default_paths(app: tauri::AppHandle) -> Result<DefaultPaths, String> {
    let root = find_project_root();
    let data_dir = app_data_dir(&app)?;
    let model_root = selected_model_root(&app, None)?.path;
    let h3_model_root = resolve_h3_model_root(&app, Some(&model_root.to_string_lossy()), None)?;
    let wearact_model_root = resolve_wearact_model_root(&app, Some(&model_root.to_string_lossy()), None)?;
    let loxi_model_root = resolve_loxi_model_root(&app, Some(&model_root.to_string_lossy()), None)?;
    let work_dir = data_dir.join("work");
    let engine_path = engine_binary_path(&app, &root);
    let h3_engine_path = h3_engine_binary_path(&app, &root);
    let wearact_engine_path = wearact_engine_binary_path(&app, &root);
    let loxi_engine_path = loxi_engine_binary_path(&app, &root);
    let image_path = {
        let p1 = root.join("assets").join("demo").join("avatar_example_image.png");
        let p2 = root.join("assets").join("portrait.png");
        // Installed builds ship the default portrait as a bundle resource; the
        // repo-relative paths above only resolve in a source checkout.
        let bundled = app
            .path()
            .resource_dir()
            .ok()
            .map(|d| d.join("resources").join("portrait.png"))
            .filter(|p| p.is_file());
        if is_nvidia_package(&app) {
            bundled.unwrap_or_else(|| PathBuf::from("resources/portrait.png"))
        } else if p1.is_file() {
            p1
        } else if p2.is_file() {
            p2
        } else if let Some(p) = bundled {
            p
        } else {
            p2
        }
    };
    let clean_path = |p: &Path| -> String {
        let s = p.to_string_lossy().to_string();
        #[cfg(target_os = "windows")]
        if let Some(stripped) = s.strip_prefix(r"\\?\") {
            return stripped.to_string();
        }
        s
    };
    Ok(DefaultPaths {
        project_root: clean_path(&root),
        model_root: clean_path(&model_root),
        h3_model_root: clean_path(&h3_model_root),
        wearact_model_root: clean_path(&wearact_model_root),
        loxi_model_root: clean_path(&loxi_model_root),
        work_dir: clean_path(&work_dir),
        engine_path: clean_path(&engine_path),
        h3_engine_path: clean_path(&h3_engine_path),
        wearact_engine_path: clean_path(&wearact_engine_path),
        loxi_engine_path: clean_path(&loxi_engine_path),
        image_path: clean_path(&image_path),
    })
}

fn check_components(root: &Path, specs: &[(&str, &str, &str, &str)]) -> Vec<ModelComponentStatus> {
    specs
        .iter()
        .map(|(id, name, category, rel)| {
            let full = root.join(rel);
            let exists = full.exists() && dir_size(&full) > 0;
            let size_bytes = if exists { dir_size(&full) } else { 0 };
            ModelComponentStatus {
                id: (*id).to_string(),
                name: (*name).to_string(),
                category: (*category).to_string(),
                rel_path: (*rel).to_string(),
                exists,
                size_bytes,
            }
        })
        .collect()
}

fn build_family(
    root: &Path,
    id: &str,
    name: &str,
    description_zh: &str,
    description_en: &str,
    status: &str,
    specs: &[(&str, &str, &str, &str)],
) -> ModelFamilyStatus {
    let components = check_components(root, specs);
    let ready_count = components.iter().filter(|c| c.exists).count();
    let total_count = components.len();
    let total_size_bytes = components.iter().map(|c| c.size_bytes).sum();
    ModelFamilyStatus {
        id: id.to_string(),
        name: name.to_string(),
        description_zh: description_zh.to_string(),
        description_en: description_en.to_string(),
        status: status.to_string(),
        ready_count,
        total_count,
        total_size_bytes,
        components,
    }
}

#[tauri::command]
fn inspect_models_grouped(
    app: tauri::AppHandle,
    model_root: String,
    h3_model_root: Option<String>,
    wearact_model_root: Option<String>,
    loxi_model_root: Option<String>,
) -> Vec<ModelModuleStatus> {
    let root = {
        let p = PathBuf::from(model_root.trim());
        if p.is_absolute() {
            p
        } else {
            find_project_root().join(p)
        }
    };
    let h3_root = resolve_h3_model_root(&app, Some(&model_root), h3_model_root.as_deref())
        .unwrap_or_else(|_| root.join("h3"));
    let wearact_root = resolve_wearact_model_root(&app, Some(&model_root), wearact_model_root.as_deref())
        .unwrap_or_else(|_| root.join("wearact-480p-fp8"));
    let loxi_root = resolve_loxi_model_root(&app, Some(&model_root), loxi_model_root.as_deref())
        .unwrap_or_else(|_| root.join("Loxi-Edit-FP8"));
    let h3_dit_rel = if h3_root.join("diffusion_models/minimax_h3_sensenova_realita_v1_mlx_int4.safetensors").is_file() {
        "diffusion_models/minimax_h3_sensenova_realita_v1_mlx_int4.safetensors"
    } else if h3_root.join("diffusion_models/minimax_h3_sensenova_realita_v1_mlx_int8.safetensors").is_file() {
        "diffusion_models/minimax_h3_sensenova_realita_v1_mlx_int8.safetensors"
    } else {
        "diffusion_models/minimax_h3_sensenova_realita_v1_pruned_nvfp4_convrot.safetensors"
    };
    let h3_te_rel = if h3_root.join("text_encoders/qwen3vl_32b_minimax_h3_mlx_int4.safetensors").is_file() {
        "text_encoders/qwen3vl_32b_minimax_h3_mlx_int4.safetensors"
    } else if h3_root.join("text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors").is_file() {
        "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
    } else {
        "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_convrot.safetensors"
    };
    let s3_is_mlx = models::vidu_s3_mlx_core_ready(&root);
    let s3_diff_rel = if s3_is_mlx { "avatar-mini" } else { "diffusion_models" };
    let s3_vae_rel = if s3_is_mlx { "lightvae" } else { "vae" };
    let s3_te_rel = if s3_is_mlx { "local/t5gemma-9b-9b-prefixlm-it-encoder-mlx-int4-g64" } else { "text_encoders" };
    let s3_audio_rel = if s3_is_mlx { "local/wav2vec" } else { "audio_encoders" };
    let wa_dit_rel = if wearact_root.join("wearact-480p-mlx-int4-g64.safetensors").is_file() {
        "wearact-480p-mlx-int4-g64.safetensors"
    } else if wearact_root.join("wearact-480p-mlx-int8-g64.safetensors").is_file() {
        "wearact-480p-mlx-int8-g64.safetensors"
    } else {
        "wearact-480p-fp8-e4m3.safetensors"
    };
    let lx_dit_rel = if loxi_root.join("loxi_high_mlx_int8_g64.safetensors").is_file() {
        "loxi_high_mlx_int8_g64.safetensors"
    } else if loxi_root.join("loxi_high_mlx_int4_g64.safetensors").is_file() {
        "loxi_high_mlx_int4_g64.safetensors"
    } else {
        "loxi_high_fp8_e4m3.safetensors"
    };

    vec![
        ModelModuleStatus {
            id: "video".to_string(),
            name_zh: "视频生成".to_string(),
            name_en: "Video Generation".to_string(),
            subtitle_zh: "数字人视频驱动主干与编解码器（支持 Vidu-S3 / SenseNova-Realita H3 切换）".to_string(),
            subtitle_en: "Avatar video generation backbones and their VAE / encoder suites (Vidu-S3 & SenseNova-Realita H3)".to_string(),
            families: vec![
                build_family(
                    &root,
                    "vidu-s3",
                    "Vidu-S3 Avatar Mini",
                    "当前实时口型同步视频生成架构（INT4 Backbone + Refiner + LightVAE）",
                    "Current real-time audio-driven avatar video architecture (INT4 Backbone + Refiner + LightVAE)",
                    "active",
                    &[
                        ("vidu-s3-diffusion", "Diffusion Backbone & Refiner", "Backbone", s3_diff_rel),
                        ("vidu-s3-vae", "Video & Audio VAE", "VAE", s3_vae_rel),
                        ("vidu-s3-text", "Text Encoders (T5-Gemma 9B INT4)", "Text Encoder", s3_te_rel),
                        ("vidu-s3-audio", "Audio Encoders (Wav2Vec2)", "Audio Encoder", s3_audio_rel),
                    ],
                ),
                build_family(
                    &h3_root,
                    "realita-h3",
                    "SenseNova-Realita V1.0 (H3)",
                    if cfg!(target_os = "macos") {
                        "新一代 MiniMax-H3 实时交互数字人架构（MLX Q4 DiT + Qwen3-VL-32B Q4 + FAST8 VAE）"
                    } else {
                        "新一代 MiniMax-H3 实时交互数字人架构（NVFP4 DiT + Qwen3-VL-32B + FAST8 / Sol-24L VAE）"
                    },
                    if cfg!(target_os = "macos") {
                        "SenseNova-Realita V1.0 (MiniMax-H3) real-time avatar suite (MLX Q4 DiT + Qwen3-VL-32B Q4 + FAST8 VAE)"
                    } else {
                        "SenseNova-Realita V1.0 (MiniMax-H3) real-time avatar suite (NVFP4 DiT + Qwen3-VL-32B + FAST8 / Sol-24L VAE)"
                    },
                    "active",
                    &[
                        (
                            "h3_dit_nvfp4",
                            if cfg!(target_os = "macos") {
                                "Realita H3 DiT · MLX Q4/Q8 (Apple Silicon)"
                            } else {
                                "Realita H3 DiT · NVFP4 (AMD ROCm / SM89)"
                            },
                            if cfg!(target_os = "macos") { "DiT (MLX Q4)" } else { "DiT (NVFP4)" },
                            h3_dit_rel,
                        ),
                        (
                            "h3_dit_svdquant",
                            "Realita H3 DiT · SVDQuant NVFP4 (RTX 5090 / SM120)",
                            "DiT (SM120)",
                            "diffusion_models/minimax_h3_sensenova_realita_v1_pruned_svdquant_nvfp4.safetensors",
                        ),
                        (
                            "h3_text_encoder",
                            "Qwen3-VL-32B (MLX INT4 / INT8 / NVFP4) & Tokenizer",
                            "Text Encoder",
                            h3_te_rel,
                        ),
                        (
                            "h3_vae_core",
                            "H3 Video VAE (FP16) + FAST8 + Audio VAE",
                            "VAE Core",
                            "vae/minimax_h3_video_vae_fp16.safetensors",
                        ),
                        (
                            "h3_vae_sol24",
                            "Sol-H3 24L VAE (高画质可选)",
                            "VAE 24L",
                            "vae/fast_h3_vae_noncausal_24l_bf16.safetensors",
                        ),
                    ],
                ),
            ],
        },
        ModelModuleStatus {
            id: "video-edit".to_string(),
            name_zh: "实时视频编辑 (换衣 / 换人)".to_string(),
            name_en: "Live Video Editing (Try-On / Swap)".to_string(),
            subtitle_zh: if cfg!(target_os = "macos") {
                "纯 MLX Metal 实时视频换衣 (WearAct-480p) 与零提示词实时换人 (Loxi-Edit)".to_string()
            } else if is_amd_package(&app) {
                "纯原生 C++/HIP FP8 实时视频换衣 (WearAct-480p) 与零提示词实时换人 (Loxi-Edit)".to_string()
            } else {
                "纯原生 C++/CUDA FP8 实时视频换衣 (WearAct-480p) 与零提示词实时换人 (Loxi-Edit)".to_string()
            },
            subtitle_en: if cfg!(target_os = "macos") {
                "Native MLX Metal real-time virtual try-on (WearAct-480p) and zero-prompt character swap (Loxi-Edit)".to_string()
            } else if is_amd_package(&app) {
                "Native C++/HIP FP8 real-time virtual try-on (WearAct-480p) and zero-prompt character swap (Loxi-Edit)".to_string()
            } else {
                "Native C++/CUDA FP8 real-time virtual try-on (WearAct-480p) and zero-prompt character swap (Loxi-Edit)".to_string()
            },
            families: vec![
                build_family(
                    &wearact_root,
                    "wearact-480p",
                    if cfg!(target_os = "macos") {
                        "WearAct-480p (MLX Q4/FP8 + LightVAE)"
                    } else {
                        "WearAct-480p (FP8 + LightVAE)"
                    },
                    "实时视频换衣模型（5B DiT + Wan2.2 Causal VAE Encoder + LightVAE 64-ch Decoder）",
                    "Real-time video virtual try-on (5B DiT + Wan2.2 Causal VAE Encoder + LightVAE 64-ch Decoder)",
                    "active",
                    &[
                        ("wearact_dit", "WearAct-480p DiT (MLX Q4 / FP8)", "DiT", wa_dit_rel),
                        ("wearact_vae_enc", "Wan2.2 Causal VAE Encoder BF16", "VAE Enc", "wan22_vae_encoder_bf16.safetensors"),
                        ("wearact_vae_dec", "LightVAE Wan2.2 64-ch Decoder", "VAE Dec", "lightvae_wan22_64ch_decoder.safetensors"),
                    ],
                ),
                build_family(
                    &loxi_root,
                    "loxi-edit",
                    if cfg!(target_os = "macos") {
                        "Loxi-Edit (MLX Q8/FP8 + Wan2.1 VAE)"
                    } else {
                        "Loxi-Edit (FP8 + Wan2.1 VAE)"
                    },
                    "零提示词实时视频换人模型（High/Low DiT + Wan2.1 Full / LightVAE 24-ch）",
                    "Zero-prompt real-time video character swap (High/Low DiT + Wan2.1 Full / LightVAE 24-ch)",
                    "active",
                    &[
                        ("loxi_dit", "Loxi-Edit High + Low DiT (MLX Q8 / FP8)", "DiT", lx_dit_rel),
                        ("loxi_vae_full", "Wan2.1 Full 96-ch VAE BF16", "VAE Full", "wan21_vae_bf16.safetensors"),
                        ("loxi_vae_light", "LightVAE Wan2.1 24-ch Fast VAE", "VAE Fast", "lightvaew2_1_bf16.safetensors"),
                    ],
                ),
            ],
        },
        ModelModuleStatus {
            id: "vsr".to_string(),
            name_zh: "画质超分 (VSR)".to_string(),
            name_en: "Super-Resolution (VSR)".to_string(),
            subtitle_zh: "实时视频放大与画质增强模型".to_string(),
            subtitle_en: "Real-time video upscaling and enhancement models".to_string(),
            families: vec![
                build_family(
                    &root,
                    "nanovsr",
                    "NanoVSR x4",
                    "轻量级 2×/4× 实时视频超分模型",
                    "Lightweight 2x/4x real-time video super-resolution",
                    "active",
                    &[("nanovsr-x4", "NanoVSR 644K x4", "Upscaler", "upscale_models")],
                ),
                build_family(
                    &root,
                    "vsr-other",
                    "其他超分模型（可扩展）",
                    "预留 Real-ESRGAN / AnimeSharp / UltraSharp 等超分模型接入位",
                    "Extensible slot for Real-ESRGAN / AnimeSharp / UltraSharp",
                    "planned",
                    &[("realesrgan", "Real-ESRGAN / Custom VSR", "Upscaler", "upscale_models/custom")],
                ),
            ],
        },
        ModelModuleStatus {
            id: "tts".to_string(),
            name_zh: "语音合成与克隆 (TTS)".to_string(),
            name_en: "Speech Synthesis & Cloning (TTS)".to_string(),
            subtitle_zh: "本地直接运行，无需启动视频服务即可完成音色试听与克隆".to_string(),
            subtitle_en: "Runs locally in-app for voice preview and zero-shot cloning without external servers".to_string(),
            families: vec![
                build_family(
                    &root,
                    "moss-tts-nano",
                    "MOSS-TTS-Nano (ONNX)",
                    "48kHz 立体声零样本音色克隆与语音合成（内置中/英多音色）",
                    "48kHz stereo zero-shot voice cloning & TTS with built-in multilingual voices",
                    "active",
                    &[
                        ("moss-tts-lm", "MOSS-TTS-Nano 100M (Prefill / Decode / Sampler)", "TTS LM", "tts/moss-tts-nano-onnx/MOSS-TTS-Nano-100M-ONNX"),
                        ("moss-audio-codec", "MOSS Audio Tokenizer (Encode / Decode)", "Audio Codec", "tts/moss-tts-nano-onnx/MOSS-Audio-Tokenizer-Nano-ONNX"),
                    ],
                ),
                build_family(
                    &root,
                    "tts-other",
                    "其他 TTS 模型（可扩展）",
                    "预留 Qwen3-TTS / Fish-Speech / IndexTTS 等多引擎接入位",
                    "Extensible slot for Qwen3-TTS / Fish-Speech / IndexTTS",
                    "planned",
                    &[("qwen3-tts", "Qwen3-TTS / Custom TTS", "TTS Engine", "tts/qwen3-tts")],
                ),
            ],
        },
        ModelModuleStatus {
            id: "asr".to_string(),
            name_zh: "语音识别 (ASR)".to_string(),
            name_en: "Speech Recognition (ASR)".to_string(),
            subtitle_zh: "低延迟多语种实时语音转写".to_string(),
            subtitle_en: "Low-latency multilingual speech-to-text models".to_string(),
            families: vec![
                build_family(
                    &root,
                    "sensevoice",
                    "SenseVoice-Small-INT8",
                    "本地 ONNX 多语种语音识别（支持标点与 ITN）",
                    "Local ONNX multilingual ASR with punctuation & ITN",
                    "active",
                    &[("sensevoice-int8", "SenseVoice-Small INT8 ONNX", "ASR", "asr/sensevoice-small-int8")],
                ),
                build_family(
                    &root,
                    "asr-other",
                    "其他 ASR 模型（可扩展）",
                    "预留 Whisper / Paraformer 等识别引擎接入位",
                    "Extensible slot for Whisper / Paraformer",
                    "planned",
                    &[("whisper", "Whisper / Custom ASR", "ASR", "asr/whisper")],
                ),
            ],
        },
        ModelModuleStatus {
            id: "vad".to_string(),
            name_zh: "语音端点检测 (VAD)".to_string(),
            name_en: "Voice Activity Detection (VAD)".to_string(),
            subtitle_zh: "实时人声活动检测与断句判断".to_string(),
            subtitle_en: "Real-time speech endpoint detection".to_string(),
            families: vec![build_family(
                &root,
                "silero-vad",
                "Silero VAD v5",
                "轻量级 ONNX 实时人声起止检测",
                "Lightweight ONNX real-time voice activity detector",
                "active",
                &[("silero-vad-v5", "Silero VAD v5 ONNX", "VAD", "vad/silero_vad.onnx")],
            )],
        },
    ]
}

#[tauri::command]
fn inspect_models(app: tauri::AppHandle, model_root: String) -> Vec<ModelComponentStatus> {
    inspect_models_grouped(app, model_root, None, None, None)
        .into_iter()
        .flat_map(|m| m.families)
        .filter(|f| f.status == "active")
        .flat_map(|f| f.components)
        .collect()
}

// ---- Standalone MOSS TTS & Voice Cloning (Zero server required) ----

fn standalone_voice_paths(
    app: &tauri::AppHandle,
    model_root: &str,
    work_dir: &str,
) -> Result<(PathBuf, PathBuf), String> {
    if isolated_data_root().is_some() {
        let model_root = selected_model_root(app, None)?.path;
        let work = desktop_paths::work_root(PathBuf::new(), Some(&app_data_dir(app)?))?;
        return Ok((resolve_moss_dir(&model_root.to_string_lossy()), work.join("voices")));
    }
    Ok((resolve_moss_dir(model_root), resolve_work_voices_dir(work_dir)))
}

async fn ensure_moss_loaded(
    moss_state: &SharedMoss,
    moss_dir: PathBuf,
    voices_dir: PathBuf,
) -> Result<(), String> {

    {
        let guard = moss_state.lock().await;
        if guard.engine.is_some()
            && guard.loaded_moss_dir.as_deref() == Some(moss_dir.as_path())
            && guard.loaded_voices_dir.as_deref() == Some(voices_dir.as_path())
        {
            return Ok(());
        }
    }

    if !moss_weights_ready(&moss_dir) {
        return Err(format!(
            "MOSS-TTS-Nano 模型未就绪，请检查模型目录：{}",
            moss_dir.display()
        ));
    }

    let m_dir = moss_dir.clone();
    let v_dir = voices_dir.clone();
    let engine = tokio::task::spawn_blocking(move || MossTts::load(&m_dir, &v_dir))
        .await
        .map_err(|e| format!("MOSS load task failed: {}", e))??;

    let mut guard = moss_state.lock().await;
    guard.engine = Some(engine);
    guard.loaded_moss_dir = Some(moss_dir);
    guard.loaded_voices_dir = Some(voices_dir);
    Ok(())
}

#[tauri::command]
async fn moss_list_voices(
    app: tauri::AppHandle,
    moss_state: State<'_, SharedMoss>,
    model_root: String,
    work_dir: String,
) -> Result<MossVoiceCatalog, String> {
    let (moss_dir, voices_dir) = standalone_voice_paths(&app, &model_root, &work_dir)?;
    let model_exists = moss_weights_ready(&moss_dir);

    // If full engine is already loaded for the same paths, return its live voice list
    {
        let guard = moss_state.lock().await;
        if let Some(eng) = guard.engine.as_ref() {
            if guard.loaded_moss_dir.as_deref() == Some(moss_dir.as_path())
                && guard.loaded_voices_dir.as_deref() == Some(voices_dir.as_path())
            {
                return Ok(MossVoiceCatalog {
                    ready: true,
                    model_exists,
                    moss_dir: moss_dir.to_string_lossy().to_string(),
                    default_voice: eng.default_voice.clone(),
                    voices: eng.list_voices(),
                    error: None,
                });
            }
        }
    }

    // Fast metadata-only scan (no heavy ONNX load needed just to browse voices)
    match MossTts::list_voices_fast(&moss_dir, &voices_dir) {
        Ok((voices, default_voice)) => Ok(MossVoiceCatalog {
            ready: model_exists,
            model_exists,
            moss_dir: moss_dir.to_string_lossy().to_string(),
            default_voice,
            voices,
            error: if model_exists {
                None
            } else {
                Some(format!(
                    "已读取音色清单，但部分 MOSS ONNX 权重缺失：{}",
                    moss_dir.display()
                ))
            },
        }),
        Err(e) => Ok(MossVoiceCatalog {
            ready: false,
            model_exists: false,
            moss_dir: moss_dir.to_string_lossy().to_string(),
            default_voice: String::new(),
            voices: Vec::new(),
            error: Some(e),
        }),
    }
}

#[tauri::command]
async fn moss_clone_draft(
    app: tauri::AppHandle,
    moss_state: State<'_, SharedMoss>,
    model_root: String,
    work_dir: String,
    audio_bytes: Vec<u8>,
) -> Result<CloneDraftResult, String> {
    let moss_arc = moss_state.inner().clone();
    let (moss_dir, voices_dir) = standalone_voice_paths(&app, &model_root, &work_dir)?;
    ensure_moss_loaded(&moss_arc, moss_dir, voices_dir).await?;

    let stereo = tokio::task::spawn_blocking(move || decode_audio_to_stereo_48k(&audio_bytes))
        .await
        .map_err(|e| format!("Decode task failed: {}", e))??;
    let duration_s = ((stereo.len() / 2) as f64 / (TTS_SAMPLE_RATE as f64)).min(15.0);

    let (clone_id, frames) = tokio::task::spawn_blocking(move || -> Result<(String, usize), String> {
        let mut guard = moss_arc.blocking_lock();
        let eng = guard
            .engine
            .as_mut()
            .ok_or_else(|| "MOSS TTS engine not loaded".to_string())?;
        let codes = eng.encode_reference(&stereo)?;
        let frames = codes.len();
        guard.next_id += 1;
        let clone_id = format!("moss_clone_{}", guard.next_id);
        guard.drafts.insert(clone_id.clone(), (codes, duration_s));
        Ok((clone_id, frames))
    })
    .await
    .map_err(|e| format!("Clone task failed: {}", e))??;

    Ok(CloneDraftResult {
        clone_id,
        frames,
        duration_s,
    })
}

#[tauri::command]
async fn moss_preview_clone(
    app: tauri::AppHandle,
    moss_state: State<'_, SharedMoss>,
    model_root: String,
    work_dir: String,
    clone_id: String,
    text: String,
) -> Result<Vec<u8>, String> {
    let moss_arc = moss_state.inner().clone();
    let (moss_dir, voices_dir) = standalone_voice_paths(&app, &model_root, &work_dir)?;
    ensure_moss_loaded(&moss_arc, moss_dir, voices_dir).await?;

    tokio::task::spawn_blocking(move || -> Result<Vec<u8>, String> {
        let mut guard = moss_arc.blocking_lock();
        let codes = guard
            .drafts
            .get(&clone_id)
            .map(|(c, _)| c.clone())
            .ok_or_else(|| "Clone draft not found".to_string())?;
        let eng = guard
            .engine
            .as_mut()
            .ok_or_else(|| "MOSS TTS engine not loaded".to_string())?;
        let pcm = eng.synthesize_with_codes(&text, &codes)?;
        encode_wav_stereo_48k(&pcm)
    })
    .await
    .map_err(|e| format!("Preview task failed: {}", e))?
}

#[tauri::command]
async fn moss_preview_voice(
    app: tauri::AppHandle,
    moss_state: State<'_, SharedMoss>,
    model_root: String,
    work_dir: String,
    voice_id: String,
    text: String,
) -> Result<Vec<u8>, String> {
    let moss_arc = moss_state.inner().clone();
    let (moss_dir, voices_dir) = standalone_voice_paths(&app, &model_root, &work_dir)?;
    ensure_moss_loaded(&moss_arc, moss_dir, voices_dir).await?;

    tokio::task::spawn_blocking(move || -> Result<Vec<u8>, String> {
        let mut guard = moss_arc.blocking_lock();
        let eng = guard
            .engine
            .as_mut()
            .ok_or_else(|| "MOSS TTS engine not loaded".to_string())?;
        let pcm = eng.synthesize(&text, &voice_id)?;
        encode_wav_stereo_48k(&pcm)
    })
    .await
    .map_err(|e| format!("Voice preview task failed: {}", e))?
}

#[tauri::command]
async fn moss_save_clone(
    app: tauri::AppHandle,
    moss_state: State<'_, SharedMoss>,
    model_root: String,
    work_dir: String,
    clone_id: String,
    name: String,
) -> Result<SaveCloneResult, String> {
    let moss_arc = moss_state.inner().clone();
    let (moss_dir, voices_dir) = standalone_voice_paths(&app, &model_root, &work_dir)?;
    ensure_moss_loaded(&moss_arc, moss_dir, voices_dir).await?;

    let mut guard = moss_arc.lock().await;
    let Some((codes, _)) = guard.drafts.remove(&clone_id) else {
        return Err("Clone draft not found".to_string());
    };
    let clean_slug: String = name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect();
    let suffix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() % 100000)
        .unwrap_or(0);
    let voice_id = if clean_slug.is_empty() {
        format!("custom_{}", suffix)
    } else {
        format!("custom_{}_{}", clean_slug.to_ascii_lowercase(), suffix)
    };
    let eng = guard
        .engine
        .as_mut()
        .ok_or_else(|| "MOSS TTS engine not loaded".to_string())?;
    eng.save_custom_voice(voice_id.clone(), name.trim().to_string(), codes)?;
    let voices = eng.list_voices();
    Ok(SaveCloneResult {
        voice: voice_id,
        voices,
    })
}

#[tauri::command]
async fn moss_delete_voice(
    app: tauri::AppHandle,
    moss_state: State<'_, SharedMoss>,
    model_root: String,
    work_dir: String,
    voice_id: String,
) -> Result<Vec<VoiceInfo>, String> {
    let (moss_dir, voices_dir) = standalone_voice_paths(&app, &model_root, &work_dir)?;
    let mut guard = moss_state.lock().await;
    let same_dir = guard.loaded_voices_dir.as_deref() == Some(voices_dir.as_path());
    if same_dir {
        if let Some(eng) = guard.engine.as_mut() {
            eng.delete_custom_voice(&voice_id)?;
            return Ok(eng.list_voices());
        }
    }
    delete_custom_voice_file(&voices_dir, &voice_id)?;
    let (voices, _) = MossTts::list_voices_fast(&moss_dir, &voices_dir)?;
    Ok(voices)
}

// ---- Native Live Server Commands ----

#[tauri::command]
fn get_backend_state(state: State<'_, SharedHost>) -> BackendState {
    let guard = state.lock().expect("host lock poisoned");
    BackendState {
        running: guard.running,
        endpoint: guard.endpoint.clone(),
        pid: if guard.running { Some(std::process::id()) } else { None },
    }
}

#[tauri::command]
async fn get_backend_logs(state: State<'_, SharedHost>) -> Result<Vec<String>, String> {
    let (base_logs, engine_state) = {
        let guard = state.lock().map_err(|e| e.to_string())?;
        (guard.logs.clone(), guard.engine_state.clone())
    };
    if let Some(es) = engine_state {
        let mut combined = base_logs;
        let engine_logs = es.logs.lock().await.clone();
        combined.extend(engine_logs);
        return Ok(combined);
    }
    Ok(base_logs)
}

#[tauri::command]
async fn start_backend(app: tauri::AppHandle, state: State<'_, SharedHost>, args: StartNativeArgs) -> Result<BackendState, String> {
    let port = args.port.unwrap_or(if is_nvidia_package(&app) { 18894 } else { 8894 });
    let endpoint = format!("http://127.0.0.1:{}", port);
    let model_root = selected_model_root(&app, Some(&args.model_root))?.path;
    let isolated_data = if isolated_data_root().is_some() {
        Some(app_data_dir(&app)?)
    } else {
        None
    };
    let work_dir = desktop_paths::work_root(PathBuf::from(&args.work_dir), isolated_data.as_deref())?;

    {
        let mut guard = state.lock().map_err(|e| e.to_string())?;
        if let Some(handle) = guard.server_task.take() {
            handle.abort();
        }
        guard.engine_state = None;
        guard.running = false;
        guard.logs.clear();
        guard.logs.push(format!("[native] Starting LocAvatar native server on {}", endpoint));
    }

    let project_root = find_project_root();
    let engine_path = {
        let req = PathBuf::from(args.engine_path.trim());
        if !args.engine_path.trim().is_empty() && req.is_file() {
            req
        } else {
            engine_binary_path(&app, &project_root)
        }
    };
    let h3_engine_path = args
        .h3_engine_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            let detected = h3_engine_binary_path(&app, &project_root);
            detected.is_file().then_some(detected)
        });
    let h3_model_root = resolve_h3_model_root(
        &app,
        Some(&model_root.to_string_lossy()),
        args.h3_model_root.as_deref(),
    )?;
    let wearact_engine_path = args
        .wearact_engine_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            let detected = wearact_engine_binary_path(&app, &project_root);
            detected.is_file().then_some(detected)
        });
    let wearact_model_root = resolve_wearact_model_root(
        &app,
        Some(&model_root.to_string_lossy()),
        args.wearact_model_root.as_deref(),
    )?;
    let loxi_engine_path = args
        .loxi_engine_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            let detected = loxi_engine_binary_path(&app, &project_root);
            detected.is_file().then_some(detected)
        });
    let loxi_model_root = resolve_loxi_model_root(
        &app,
        Some(&model_root.to_string_lossy()),
        args.loxi_model_root.as_deref(),
    )?;
    let nanovsr_engine_path = {
        let detected = nanovsr_binary_path(&app, &project_root);
        detected.is_file().then_some(detected)
    };
    let presets_dir = {
        let mut found = None;
        if let Ok(res_dir) = app.path().resource_dir() {
            for cand in [res_dir.join("resources").join("presets"), res_dir.join("presets")] {
                if cand.is_dir() {
                    found = Some(cand);
                    break;
                }
            }
        }
        if found.is_none() {
            for cand in [
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("resources").join("presets"),
                project_root.join("apps").join("desktop").join("src-tauri").join("resources").join("presets"),
            ] {
                if cand.is_dir() {
                    found = Some(cand);
                    break;
                }
            }
        }
        found
    };
    let initial_video_engine = args
        .video_engine
        .as_deref()
        .map(str::trim)
        .filter(|s| *s == "h3" || *s == "vidu-s3")
        .unwrap_or("vidu-s3")
        .to_string();

    let paths = EnginePaths {
        engine_path,
        h3_engine_path,
        h3_worker_script: h3_worker_script_path(&app, &project_root),
        h3_model_root,
        wearact_engine_path,
        wearact_model_root,
        loxi_engine_path,
        loxi_model_root,
        nanovsr_engine_path,
        presets_dir,
        model_root,
        image_path: PathBuf::from(&args.image_path),
        work_dir,
        initial_video_engine,
    };

    let engine_state = NativeEngineState::new(paths);
    let engine_init = engine_state.clone();
    let engine_srv = engine_state.clone();

    let server_task = tauri::async_runtime::spawn(async move {
        let init_handle = tauri::async_runtime::spawn(async move {
            if let Err(e) = engine_init.initialize().await {
                *engine_init.phase.write().await = "error".to_string();
                *engine_init.error.write().await = Some(e.clone());
                engine_init.log(format!("[error] {}", e)).await;
            }
        });
        let _ = start_http_server(engine_srv, port).await;
        init_handle.abort();
    });

    let mut guard = state.lock().map_err(|e| e.to_string())?;
    guard.engine_state = Some(engine_state);
    guard.server_task = Some(server_task);
    guard.running = true;
    guard.endpoint = endpoint.clone();

    Ok(BackendState {
        running: true,
        endpoint,
        pid: Some(std::process::id()),
    })
}

#[tauri::command]
fn stop_backend(state: State<'_, SharedHost>) -> Result<(), String> {
    let mut guard = state.lock().map_err(|e| e.to_string())?;
    if let Some(handle) = guard.server_task.take() {
        handle.abort();
    }
    guard.engine_state = None;
    guard.running = false;
    guard.logs.push("[native] Stopped native server.".to_string());
    Ok(())
}

#[tauri::command]
fn get_default_poster(image_path: Option<String>) -> Result<Vec<u8>, String> {
    let root = find_project_root();
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = image_path {
        let pb = PathBuf::from(p.trim());
        if !pb.as_os_str().is_empty() {
            candidates.push(if pb.is_absolute() { pb } else { root.join(pb) });
        }
    }
    candidates.push(root.join("assets").join("demo").join("avatar_example_image.png"));
    candidates.push(root.join("assets").join("portrait.png"));

    for path in candidates {
        if path.is_file() {
            return std::fs::read(&path).map_err(|e| format!("Read poster failed: {}", e));
        }
    }
    Err("Default poster image not found".to_string())
}

#[tauri::command]
fn open_path_in_explorer(path: String) -> Result<(), String> {
    #[cfg(target_os = "windows")]
    let status = Command::new("explorer").arg(&path).spawn();
    #[cfg(target_os = "macos")]
    let status = Command::new("open").arg(&path).spawn();
    #[cfg(target_os = "linux")]
    let status = Command::new("xdg-open").arg(&path).spawn();

    status.map(|_| ()).map_err(|e| e.to_string())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let host: SharedHost = Arc::new(Mutex::new(NativeHost::default()));
    let host_on_exit = host.clone();
    let moss: SharedMoss = Arc::new(tokio::sync::Mutex::new(StandaloneMossState::default()));

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(host)
        .manage(moss)
        .manage(ModelsState {
            cancel: Arc::new(AtomicBool::new(false)),
            h3_cancel: Arc::new(AtomicBool::new(false)),
            wearact_cancel: Arc::new(AtomicBool::new(false)),
            loxi_cancel: Arc::new(AtomicBool::new(false)),
        })
        .invoke_handler(tauri::generate_handler![
            get_platform_info,
            get_default_paths,
            get_default_poster,
            inspect_models,
            inspect_models_grouped,
            models_manifest,
            models_status,
            models_download,
            models_cancel,
            h3_models_manifest,
            h3_models_status,
            h3_models_download,
            h3_models_cancel,
            wearact_models_status,
            wearact_models_download,
            wearact_models_cancel,
            loxi_models_status,
            loxi_models_download,
            loxi_models_cancel,
            delete_model_component,
            moss_list_voices,
            moss_clone_draft,
            moss_preview_clone,
            moss_preview_voice,
            moss_save_clone,
            moss_delete_voice,
            get_backend_state,
            get_backend_logs,
            start_backend,
            stop_backend,
            open_path_in_explorer
        ])
        .on_window_event(move |window, event| {
            if let tauri::WindowEvent::Destroyed = event {
                if window.label() == "main" {
                    if let Ok(mut guard) = host_on_exit.lock() {
                        if let Some(handle) = guard.server_task.take() {
                            handle.abort();
                        }
                        guard.engine_state = None;
                        guard.running = false;
                    }
                }
            }
        })
        .setup(|app| {
            let _win = app.get_webview_window("main");
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running LocAvatar desktop");
}
