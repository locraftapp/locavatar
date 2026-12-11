use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use tauri::{Manager, State};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

const MAX_LOG_LINES: usize = 500;

struct BackendRuntime {
    child: Option<Child>,
    running: bool,
    endpoint: String,
    logs: VecDeque<String>,
}

impl Default for BackendRuntime {
    fn default() -> Self {
        Self {
            child: None,
            running: false,
            endpoint: "http://127.0.0.1:8894".to_string(),
            logs: VecDeque::with_capacity(MAX_LOG_LINES),
        }
    }
}

type SharedRuntime = Arc<Mutex<BackendRuntime>>;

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
pub struct StartBackendArgs {
    pub python_path: String,
    pub script_path: String,
    pub engine_path: String,
    pub model_root: String,
    pub image_path: String,
    pub work_dir: String,
    pub host: Option<String>,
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

fn push_log(runtime: &SharedRuntime, line: String) {
    if let Ok(mut guard) = runtime.lock() {
        if guard.logs.len() >= MAX_LOG_LINES {
            guard.logs.pop_front();
        }
        guard.logs.push_back(line);
    }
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
                return (brand, "Apple Silicon (MLX / Metal)".to_string());
            }
        }
        return ("Apple Silicon".to_string(), "Metal".to_string());
    }

    #[cfg(not(target_os = "macos"))]
    {
        let mut cmd = Command::new("nvidia-smi");
        cmd.args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]);
        #[cfg(target_os = "windows")]
        cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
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
        ("CPU / Auto".to_string(), "Local".to_string())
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
fn get_backend_state(state: State<'_, SharedRuntime>) -> BackendState {
    let mut guard = state.lock().expect("runtime lock poisoned");
    let mut pid = None;
    if let Some(child) = guard.child.as_mut() {
        match child.try_wait() {
            Ok(Some(_)) => {
                guard.running = false;
                guard.child = None;
            }
            Ok(None) => {
                guard.running = true;
                pid = Some(child.id());
            }
            Err(_) => {
                guard.running = false;
                guard.child = None;
            }
        }
    }
    BackendState {
        running: guard.running,
        endpoint: guard.endpoint.clone(),
        pid,
    }
}

#[tauri::command]
fn get_backend_logs(state: State<'_, SharedRuntime>) -> Vec<String> {
    let guard = state.lock().expect("runtime lock poisoned");
    guard.logs.iter().cloned().collect()
}

#[tauri::command]
fn start_backend(state: State<'_, SharedRuntime>, args: StartBackendArgs) -> Result<BackendState, String> {
    let host = args.host.unwrap_or_else(|| "127.0.0.1".to_string());
    let port = args.port.unwrap_or(8894);
    let endpoint = format!("http://{}:{}", host, port);

    {
        let mut guard = state.lock().map_err(|e| e.to_string())?;
        if let Some(mut existing) = guard.child.take() {
            let _ = existing.kill();
            let _ = existing.wait();
        }
        guard.logs.clear();
        guard.endpoint = endpoint.clone();
    }

    let mut cmd = Command::new(&args.python_path);
    cmd.arg(&args.script_path)
        .arg("--engine")
        .arg(&args.engine_path)
        .arg("--models")
        .arg(&args.model_root)
        .arg("--image")
        .arg(&args.image_path)
        .arg("--work")
        .arg(&args.work_dir)
        .arg("--host")
        .arg(&host)
        .arg("--port")
        .arg(port.to_string())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(target_os = "windows")]
    cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn backend: {}", e))?;

    let pid = child.id();
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let runtime_out = state.inner().clone();
    if let Some(out) = stdout {
        std::thread::spawn(move || {
            let reader = BufReader::new(out);
            for line in reader.lines().map_while(Result::ok) {
                push_log(&runtime_out, format!("[stdout] {}", line));
            }
        });
    }

    let runtime_err = state.inner().clone();
    if let Some(err) = stderr {
        std::thread::spawn(move || {
            let reader = BufReader::new(err);
            for line in reader.lines().map_while(Result::ok) {
                push_log(&runtime_err, format!("[stderr] {}", line));
            }
        });
    }

    let mut guard = state.lock().map_err(|e| e.to_string())?;
    guard.child = Some(child);
    guard.running = true;

    Ok(BackendState {
        running: true,
        endpoint,
        pid: Some(pid),
    })
}

#[tauri::command]
fn stop_backend(state: State<'_, SharedRuntime>) -> Result<(), String> {
    let mut guard = state.lock().map_err(|e| e.to_string())?;
    if let Some(mut child) = guard.child.take() {
        let _ = child.kill();
        let _ = child.wait();
    }
    guard.running = false;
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
    let runtime: SharedRuntime = Arc::new(Mutex::new(BackendRuntime::default()));
    let runtime_on_exit = runtime.clone();

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(runtime)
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
                    if let Ok(mut guard) = runtime_on_exit.lock() {
                        if let Some(mut child) = guard.child.take() {
                            let _ = child.kill();
                            let _ = child.wait();
                        }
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
