mod asr;
mod llm;
mod portrait;
mod sentencepiece;
mod server;
mod tts;
mod vad;
mod worker;

use serde::{Deserialize, Serialize};
use server::{start_http_server, EnginePaths, NativeEngineState};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use tauri::{Manager, State};
use tokio::task::JoinHandle;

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

#[derive(Serialize)]
pub struct PlatformInfo {
    pub os: String,
    pub arch: String,
    pub gpu_summary: String,
    pub recommended_backend: String,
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

fn probe_gpu_summary() -> (String, String) {
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = Command::new("sysctl").args(["-n", "machdep.cpu.brand_string"]).output() {
            let brand = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !brand.is_empty() {
                return (brand, "Apple Silicon (Metal)".to_string());
            }
        }
        return ("Apple Silicon".to_string(), "Metal".to_string());
    }

    #[cfg(not(target_os = "macos"))]
    {
        let mut cmd = Command::new("nvidia-smi");
        cmd.args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]);
        #[cfg(target_os = "windows")]
        cmd.creation_flags(0x08000000);
        if let Ok(out) = cmd.output() {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout);
                if let Some(first) = text.lines().next() {
                    let parts: Vec<&str> = first.split(',').map(|s| s.trim()).collect();
                    if parts.len() >= 2 {
                        if let Ok(mib) = parts[1].parse::<f64>() {
                            return (
                                format!("{} · {:.0} GB", parts[0], mib / 1024.0),
                                "NVIDIA CUDA".to_string(),
                            );
                        }
                    }
                    return (first.trim().to_string(), "NVIDIA CUDA".to_string());
                }
            }
        }
        ("CPU / Auto".to_string(), "Native".to_string())
    }
}

#[tauri::command]
fn get_platform_info() -> PlatformInfo {
    let (gpu_summary, recommended_backend) = probe_gpu_summary();
    PlatformInfo {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        gpu_summary,
        recommended_backend,
    }
}

#[tauri::command]
fn inspect_models(model_root: String) -> Vec<ModelComponentStatus> {
    let root = PathBuf::from(&model_root);
    let specs = [
        ("vidu-diffusion", "Vidu-S3 Diffusion", "Video Backbone", "diffusion_models"),
        ("vidu-vae", "Vidu Video VAE", "Video Decoder", "vae"),
        ("vidu-text", "Text Encoders", "Conditioning", "text_encoders"),
        ("vidu-audio", "Audio Encoders", "Lip Sync", "audio_encoders"),
        ("nanovsr", "NanoVSR x4", "Upscaler", "upscale_models"),
        ("moss-tts", "MOSS-TTS-Nano", "Speech & Cloning", "tts/moss-tts-nano-onnx"),
        ("sensevoice", "SenseVoice ASR", "Speech Recognition", "asr/sensevoice-small-int8"),
        ("silero-vad", "Silero VAD v5", "Voice Activity", "vad/silero_vad.onnx"),
    ];

    specs
        .iter()
        .map(|(id, name, category, rel)| {
            let full = root.join(rel);
            let exists = full.exists();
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
async fn start_backend(state: State<'_, SharedHost>, args: StartNativeArgs) -> Result<BackendState, String> {
    let port = args.port.unwrap_or(8894);
    let endpoint = format!("http://127.0.0.1:{}", port);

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

    let paths = EnginePaths {
        engine_path: PathBuf::from(&args.engine_path),
        model_root: PathBuf::from(&args.model_root),
        image_path: PathBuf::from(&args.image_path),
        work_dir: PathBuf::from(&args.work_dir),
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

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(host)
        .invoke_handler(tauri::generate_handler![
            get_platform_info,
            inspect_models,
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
