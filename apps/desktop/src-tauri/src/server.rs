use crate::asr::SenseVoiceAsr;
use crate::llm::{compose_reply, test_llm_connection, DialogueConfig};
use crate::local_dialogue;
use crate::portrait::{available_sizes, fit_portrait, UpscalerCheck, parse_size_preset, DEFAULT_SIZE};
use crate::tts::{encode_wav_stereo_48k, MossTts, VoiceInfo, TTS_SAMPLE_RATE};
use crate::vad::{SileroVad, VAD_CHUNK};
use crate::worker::NativeWorker;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, FromRequest, Multipart, Path as AxumPath, Request, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use axum::Router;
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, Mutex, RwLock};
use tower_http::cors::CorsLayer;

const FPS: u64 = 24;
const IDLE_SEEDS: [i64; 3] = [43, 44, 45];
#[cfg(test)]
const CROSSFADE_FRAMES: usize = 5;

#[derive(Clone)]
pub struct EnginePaths {
    pub engine_path: PathBuf,
    pub h3_engine_path: Option<PathBuf>,
    pub h3_worker_script: Option<PathBuf>,
    pub h3_model_root: PathBuf,
    pub wearact_engine_path: Option<PathBuf>,
    pub wearact_model_root: PathBuf,
    pub loxi_engine_path: Option<PathBuf>,
    pub loxi_model_root: PathBuf,
    pub nanovsr_engine_path: Option<PathBuf>,
    pub presets_dir: Option<PathBuf>,
    pub model_root: PathBuf,
    pub image_path: PathBuf,
    pub work_dir: PathBuf,
    pub initial_video_engine: String,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct VideoEngineOption {
    pub key: String,
    pub name: String,
    pub available: bool,
    pub models_ready: bool,
    pub binary_ready: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Clone, Serialize)]
pub struct StatusSnapshot {
    pub phase: String,
    pub error: Option<String>,
    pub languages: Vec<String>,
    pub busy: bool,
    pub configured_dialogue: bool,
    pub sizes: Vec<String>,
    pub size: String,
    pub fit: String,
    pub avatar_width: u32,
    pub avatar_height: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub voices: Vec<VoiceInfo>,
    pub voice: String,
    pub video_engine: String,
    pub video_engines: Vec<VideoEngineOption>,
    pub server_clock_ms: u128,
}

struct RenderedClip {
    width: u32,
    height: u32,
    frames_rgb: Vec<Vec<u8>>,
    frames_pcm: Vec<Vec<u8>>,
}

struct CloneDraft {
    codes: Vec<Vec<i32>>,
    duration_s: f64,
}

// A receipt identifies bytes actually applied, not a mutable source path.
// It lives under the same exclusive lease as portrait changes and calls.
#[derive(PartialEq, Eq)]
struct AppliedPortrait {
    source: [u8; 32],
    size: String,
    fit: String,
    native: bool,
}

impl AppliedPortrait {
    fn new(bytes: &[u8], size: &str, fit: &str, native: bool) -> Self {
        Self {
            source: Sha256::digest(bytes).into(),
            size: size.into(),
            fit: fit.into(),
            native,
        }
    }
}

pub struct NativeEngineState {
    pub paths: EnginePaths,
    pub phase: RwLock<String>,
    pub error: RwLock<Option<String>>,
    pub size: RwLock<String>,
    pub fit: RwLock<String>,
    pub avatar_dims: RwLock<(u32, u32)>,
    pub output_dims: RwLock<(u32, u32)>,
    pub portrait_png: RwLock<PathBuf>,
    pub current_voice: RwLock<String>,
    pub video_engine: RwLock<String>,
    pub worker: Mutex<Option<NativeWorker>>,
    pub tts: Mutex<Option<MossTts>>,
    pub asr: Mutex<Option<SenseVoiceAsr>>,
    pub vad_path: PathBuf,
    pub idle_loop: RwLock<Option<RenderedClip>>,
    pub clone_drafts: Mutex<HashMap<String, CloneDraft>>,
    pub next_req_id: AtomicU64,
    pub logs: Mutex<Vec<String>>,
    pub tryon_busy: AtomicBool,
    pub swap_busy: AtomicBool,
    pub tryon_last_metrics: RwLock<Option<serde_json::Value>>,
    pub swap_last_metrics: RwLock<Option<serde_json::Value>>,
    video_lease: Arc<Mutex<Option<AppliedPortrait>>>,
    upscaler: UpscalerCheck,
}

impl NativeEngineState {
    pub fn new(paths: EnginePaths) -> Arc<Self> {
        let vad_path = paths.model_root.join("vad").join("silero_vad.onnx");
        let portrait_png = paths.work_dir.join("portrait_fitted.png");
        let initial_engine = if paths.initial_video_engine == "h3" {
            "h3".to_string()
        } else {
            "vidu-s3".to_string()
        };
        Arc::new(Self {
            paths,
            phase: RwLock::new("loading".to_string()),
            error: RwLock::new(None),
            // Installing NanoVSR exposes the option; only an explicit choice
            // may opt out of the faster native-resident path.
            size: RwLock::new(DEFAULT_SIZE.to_string()),
            fit: RwLock::new("pad".to_string()),
            avatar_dims: RwLock::new((288, 512)),
            output_dims: RwLock::new((288, 512)),
            portrait_png: RwLock::new(portrait_png),
            current_voice: RwLock::new(String::new()),
            video_engine: RwLock::new(initial_engine),
            worker: Mutex::new(None),
            tts: Mutex::new(None),
            asr: Mutex::new(None),
            vad_path,
            idle_loop: RwLock::new(None),
            clone_drafts: Mutex::new(HashMap::new()),
            next_req_id: AtomicU64::new(1),
            logs: Mutex::new(Vec::new()),
            tryon_busy: AtomicBool::new(false),
            swap_busy: AtomicBool::new(false),
            tryon_last_metrics: RwLock::new(None),
            swap_last_metrics: RwLock::new(None),
            video_lease: Arc::new(Mutex::new(None)),
            upscaler: UpscalerCheck::default(),
        })
    }

    pub fn wearact_ready(&self) -> bool {
        self.paths.wearact_engine_path.as_ref().is_some_and(|p| p.is_file())
            && crate::models::wearact_core_ready(&self.paths.wearact_model_root)
    }

    pub fn loxi_ready(&self) -> bool {
        self.paths.loxi_engine_path.as_ref().is_some_and(|p| p.is_file())
            && crate::models::loxi_core_ready(&self.paths.loxi_model_root)
    }

    pub fn video_edit_vsr_available(&self) -> bool {
        self.upscaler.available(&self.paths.model_root, false)
            && self.paths.nanovsr_engine_path.as_ref().is_some_and(|p| p.is_file())
    }

    pub fn video_engine_catalog(&self) -> Vec<VideoEngineOption> {
        let s3_binary = self.paths.engine_path.is_file();
        let s3_models = (self.paths.model_root.join("avatar-mini-int4.json").is_file()
            && self.paths.model_root.join("diffusion_models").is_dir())
            || crate::models::vidu_s3_mlx_core_ready(&self.paths.model_root);
        let s3_available = s3_binary && s3_models;
        let s3_reason = if s3_available {
            None
        } else if !s3_binary {
            Some("vidu_generate binary not found".to_string())
        } else {
            Some("Vidu S3 weights not downloaded".to_string())
        };

        let h3_models = crate::models::h3_core_ready(&self.paths.h3_model_root);
        let h3_binary = self
            .paths
            .h3_engine_path
            .as_ref()
            .is_some_and(|p| p.is_file());
        let h3_available = h3_binary && h3_models;
        let h3_reason = if h3_available {
            None
        } else if !h3_models && !h3_binary {
            Some("Realita H3 weights and h3_stream_daemon engine are not installed".to_string())
        } else if !h3_models {
            Some("Realita H3 models not downloaded — install in Settings → Models".to_string())
        } else {
            Some("h3_stream_daemon engine binary not found — configure in Settings → Engine".to_string())
        };

        vec![
            VideoEngineOption {
                key: "vidu-s3".to_string(),
                name: "Vidu S3 Avatar Mini".to_string(),
                available: s3_available,
                models_ready: s3_models,
                binary_ready: s3_binary,
                reason: s3_reason,
            },
            VideoEngineOption {
                key: "h3".to_string(),
                name: "SenseNova-Realita (H3)".to_string(),
                available: h3_available,
                models_ready: h3_models,
                binary_ready: h3_binary,
                reason: h3_reason,
            },
        ]
    }

    fn resolve_python_bin(&self) -> PathBuf {
        if let Some(env_py) = std::env::var_os("LOCAVATAR_PYTHON").filter(|v| !v.is_empty()) {
            return PathBuf::from(env_py);
        }
        if let Some(script) = &self.paths.h3_worker_script {
            if let Some(repo_root) = script.ancestors().nth(5) {
                let mut candidates = vec![
                    repo_root.join(".venv").join("Scripts").join("python.exe"),
                    repo_root.join(".venv").join("bin").join("python"),
                ];
                if let Some(parent) = repo_root.parent() {
                    candidates.push(
                        parent
                            .join("locraft-app-windows")
                            .join(".venv-comfy")
                            .join("Scripts")
                            .join("python.exe"),
                    );
                }
                for candidate in candidates {
                    if candidate.is_file() {
                        return candidate;
                    }
                }
            }
        }
        if cfg!(target_os = "windows") {
            PathBuf::from("python")
        } else {
            PathBuf::from("python3")
        }
    }

    fn engine_binary_ready(&self, engine: &str) -> bool {
        match engine {
            "h3" => {
                crate::models::h3_core_ready(&self.paths.h3_model_root)
                    && self.paths.h3_engine_path.as_ref().is_some_and(|p| p.is_file())
            }
            _ => self.paths.engine_path.is_file(),
        }
    }

    pub async fn log(&self, msg: impl Into<String>) {
        let s = msg.into();
        let mut g = self.logs.lock().await;
        if g.len() >= 400 {
            g.remove(0);
        }
        g.push(s);
    }

    async fn spawn_video(&self, image: PathBuf, dims: (u32, u32), scale: u32) -> Result<NativeWorker, String> {
        let engine = self.video_engine.read().await.clone();
        self.spawn_video_for(&engine, image, dims, scale).await
    }

    async fn spawn_video_for(&self, engine: &str, image: PathBuf, dims: (u32, u32), scale: u32) -> Result<NativeWorker, String> {
        let paths = self.paths.clone();
        if engine == "h3" {
            if !crate::models::h3_core_ready(&paths.h3_model_root) {
                return Err(format!(
                    "Realita H3 models are incomplete under {}. Download them in Settings → Models.",
                    paths.h3_model_root.display()
                ));
            }
            let daemon_bin = paths
                .h3_engine_path
                .clone()
                .filter(|p| p.is_file())
                .ok_or_else(|| "H3 engine binary not found; configure its path in Settings → Engine.".to_string())?;
            let is_mlx_worker = cfg!(target_os = "macos")
                || daemon_bin
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.contains("h3_live_worker"));
            return tokio::task::spawn_blocking(move || {
                if is_mlx_worker {
                    NativeWorker::spawn_h3_mlx(
                        &daemon_bin,
                        &paths.h3_model_root,
                        &paths.model_root,
                        &image,
                        &paths.work_dir,
                        dims.0,
                        dims.1,
                        scale,
                    )
                } else {
                    NativeWorker::spawn_h3_native(
                        &daemon_bin,
                        &paths.h3_model_root,
                        &image,
                        &paths.work_dir,
                        dims.0,
                        dims.1,
                        scale,
                    )
                }
            })
            .await
            .map_err(|e| e.to_string())?;
        }

        tokio::task::spawn_blocking(move || {
            NativeWorker::spawn(&paths.engine_path, &paths.model_root, &image, &paths.work_dir,
                dims.0, dims.1, scale, &[])
        }).await.map_err(|e| e.to_string())?
    }

    // Updates run under video_lease. The committed PNG, sizes and idle buffers
    // are untouched until the candidate is ready. Only one CUDA process fits.
    async fn recover_portrait(&self, restart_native: bool, error: String) -> Response {
        let mut message = error;
        if restart_native {
            let previous = self.portrait_png.read().await.clone();
            let dims = *self.avatar_dims.read().await;
            let scale = parse_size_preset(&self.size.read().await).expect("applied preset").1;
            match self.spawn_video(previous, dims, scale).await {
                Ok(worker) => {
                    *self.worker.lock().await = Some(worker);
                    self.log(format!("Restored previous portrait after failed update: {message}")).await;
                    *self.phase.write().await = "ready".into();
                    return (StatusCode::INTERNAL_SERVER_ERROR, message).into_response();
                }
                Err(reason) => message.push_str(&format!("; could not restore previous worker: {reason}")),
            }
        }
        *self.error.write().await = Some(message.clone());
        *self.phase.write().await = "error".into();
        (StatusCode::INTERNAL_SERVER_ERROR, message).into_response()
    }

    async fn can_reuse_portrait(&self, receipt: &AppliedPortrait) -> bool {
        if self.phase.read().await.as_str() != "ready"
            || self.error.read().await.is_some()
            || !self.portrait_png.read().await.is_file()
        {
            return false;
        }
        let mut guard = self.worker.lock().await;
        match guard.as_mut() {
            None => !receipt.native,
            Some(worker) => {
                receipt.native && worker.is_alive()
                    && (worker.width, worker.height) == *self.output_dims.read().await
                    && self.idle_loop.read().await.as_ref().is_some_and(|clip| !clip.frames_rgb.is_empty())
            }
        }
    }

    pub async fn initialize(&self) -> Result<(), String> {
        let mut applied = self.video_lease.lock().await;
        *self.phase.write().await = "loading".to_string();
        *self.error.write().await = None;

        std::fs::create_dir_all(&self.paths.work_dir).map_err(|e| e.to_string())?;
        let size = self.size.read().await.clone();
        let fit = self.fit.read().await.clone();
        let out_png = self.paths.work_dir.join("portrait_fitted.png");
        let saved = self.paths.work_dir.join("applied_portrait.bin");
        let fitted = std::fs::read(&saved)
            .ok()
            .and_then(|p| fit_portrait(&p, &out_png, &size, &fit).ok().map(|dims| (p, dims)));
        let (src, (aw, ah, ow, oh)) = match fitted {
            Some(valid) => valid,
            None => {
                let src = std::fs::read(&self.paths.image_path)
                    .map_err(|e| format!("Read default portrait failed: {}", e))?;
                let dims = fit_portrait(&src, &out_png, &size, &fit)?;
                (src, dims)
            }
        };
        let active_engine = {
            let requested = self.video_engine.read().await.clone();
            if requested == "h3" && !self.engine_binary_ready("h3") && self.engine_binary_ready("vidu-s3") {
                *self.video_engine.write().await = "vidu-s3".to_string();
                "vidu-s3".to_string()
            } else {
                requested
            }
        };
        let receipt = AppliedPortrait::new(&src, &size, &fit, self.engine_binary_ready(&active_engine));
        drop(src);
        *self.avatar_dims.write().await = (aw, ah);
        *self.output_dims.write().await = (ow, oh);
        *self.portrait_png.write().await = out_png.clone();

        let (_, scale) = parse_size_preset(&size)?;
        // The native video engine is optional: without it the app still runs,
        // with TTS/ASR available and video generation disabled.
        if receipt.native {
            self.log(format!("Spawning native {active_engine} worker ({}x{}, scale={})", aw, ah, scale)).await;

            let worker = self.spawn_video_for(&active_engine, out_png.clone(), (aw, ah), scale).await?;
            let w_w = worker.width;
            let w_h = worker.height;
            *self.output_dims.write().await = (w_w, w_h);
            *self.worker.lock().await = Some(worker);

            *self.phase.write().await = "generating_idle".to_string();
            self.log("Rendering idle loop clips...").await;
            let idle = self.generate_idle_loop(w_w, w_h).await?;
            *self.idle_loop.write().await = Some(idle);
        } else {
            self.log(format!("{active_engine} engine not found: video disabled, audio-only mode.")).await;
        }

        let moss_dir = self.paths.model_root.join("tts").join("moss-tts-nano-onnx");
        let voices_dir = self.paths.work_dir.join("voices");
        self.log("Loading MOSS-TTS-Nano ONNX...").await;
        match tokio::task::spawn_blocking(move || MossTts::load(&moss_dir, &voices_dir)).await {
            Ok(Ok(tts)) => {
                *self.current_voice.write().await = tts.default_voice.clone();
                *self.tts.lock().await = Some(tts);
            }
            Ok(Err(error)) => self.log(format!("TTS unavailable; text can still reply: {error}")).await,
            Err(error) => self.log(format!("TTS initialization task failed: {error}")).await,
        }

        *applied = Some(receipt);
        *self.phase.write().await = "ready".to_string();
        self.log("LocAvatar native engine ready.").await;
        Ok(())
    }

    async fn ensure_voice_asr(&self) -> Result<(), String> {
        let mut asr = self.asr.lock().await;
        if asr.is_none() {
            let dir = self.paths.model_root.join("asr").join("sensevoice-small-int8");
            *asr = Some(tokio::task::spawn_blocking(move || SenseVoiceAsr::load(&dir))
                .await
                .map_err(|e| e.to_string())??);
        }
        Ok(())
    }

    async fn generate_idle_loop(&self, width: u32, height: u32) -> Result<RenderedClip, String> {
        let frame_rgb_bytes = (width * height * 3) as usize;
        let frame_pcm_bytes = 8000usize;

        let mut worker_guard = self.worker.lock().await;
        let worker = worker_guard.as_mut().ok_or("Worker not running")?;

        // Single calm 3.0s clip wrapped via seamless forward+reverse ping-pong (~6s cycle):
        // eliminates cross-seed ~3s repaint/jumps (especially Vidu S3 at low resolutions),
        // stays strictly within Vidu S3's 7-chunk (3.0s) KV-cache horizon before eviction,
        // and speeds up startup warmup ~3x (matching apps/web/server/vidu_live.py).
        let id = self.next_req_id.fetch_add(1, Ordering::Relaxed);
        let mut rgbs = Vec::new();
        let mut pcms = Vec::new();
        worker.render_stream(id, 3.0, true, IDLE_SEEDS[0], None, |chunk| {
            for f in 0..chunk.count {
                let r0 = f * frame_rgb_bytes;
                let r1 = r0 + frame_rgb_bytes;
                if r1 <= chunk.rgb.len() {
                    rgbs.push(chunk.rgb[r0..r1].to_vec());
                }
                let p0 = f * frame_pcm_bytes;
                let p1 = p0 + frame_pcm_bytes;
                if p1 <= chunk.pcm.len() {
                    pcms.push(chunk.pcm[p0..p1].to_vec());
                } else {
                    pcms.push(vec![0u8; frame_pcm_bytes]);
                }
            }
            Ok(())
        })?;
        Ok(pingpong_idle_clip(rgbs, pcms, width, height))
    }

    pub async fn status_snapshot(&self) -> StatusSnapshot {
        let phase = self.phase.read().await.clone();
        let error = self.error.read().await.clone();
        let size = self.size.read().await.clone();
        let fit = self.fit.read().await.clone();
        let (aw, ah) = *self.avatar_dims.read().await;
        let (ow, oh) = *self.output_dims.read().await;
        let voice = self.current_voice.read().await.clone();
        let voices = match self.tts.lock().await.as_ref() {
            Some(t) => t.list_voices(),
            None => Vec::new(),
        };
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);

        StatusSnapshot {
            phase,
            error,
            languages: vec!["zh".to_string(), "en".to_string()],
            busy: self.video_lease.try_lock().is_err(),
            configured_dialogue: false,
            sizes: available_sizes(self.upscaler.available(&self.paths.model_root, false))
                .into_iter().map(String::from).collect(),
            size,
            fit,
            avatar_width: aw,
            avatar_height: ah,
            output_width: ow,
            output_height: oh,
            voices,
            voice,
            video_engine: self.video_engine.read().await.clone(),
            video_engines: self.video_engine_catalog(),
            server_clock_ms: now_ms,
        }
    }
}

fn pingpong_idle_clip(
    mut rgbs: Vec<Vec<u8>>,
    mut pcms: Vec<Vec<u8>>,
    width: u32,
    height: u32,
) -> RenderedClip {
    let frame_pcm_bytes = 8000usize;
    let n = rgbs.len();
    if n > 2 {
        let mut rev_rgb: Vec<Vec<u8>> = rgbs[1..n - 1].iter().rev().cloned().collect();
        let rev_pcm = vec![vec![0u8; frame_pcm_bytes]; rev_rgb.len()];
        rgbs.append(&mut rev_rgb);
        pcms.extend(rev_pcm);
    }
    RenderedClip {
        width,
        height,
        frames_rgb: rgbs,
        frames_pcm: pcms,
    }
}

#[cfg(test)]
fn merge_idle_clips(
    mut clips: Vec<(Vec<Vec<u8>>, Vec<Vec<u8>>)>,
    width: u32,
    height: u32,
) -> RenderedClip {
    let frame_pcm_bytes = 8000usize;
    let mut merged_rgb = Vec::new();
    let mut merged_pcm = Vec::new();
    for idx in 0..clips.len() {
        let (rgbs, pcms) = &mut clips[idx];
        let body_end = rgbs.len().saturating_sub(CROSSFADE_FRAMES);
        for f in CROSSFADE_FRAMES..body_end {
            // Only the untouched head and tail participate in the blend.
            // Transfer the body buffers directly instead of cloning every frame.
            merged_rgb.push(std::mem::take(&mut rgbs[f]));
            merged_pcm.push(std::mem::take(&mut pcms[f]));
        }
        let rgbs = &clips[idx].0;
        let next_clip = &clips[(idx + 1) % clips.len()];
        for k in 0..CROSSFADE_FRAMES {
            let alpha = (k + 1) as f32 / (CROSSFADE_FRAMES + 1) as f32;
            let tail = &rgbs[body_end + k];
            let head = &next_clip.0[k];
            let mut blended = vec![0u8; tail.len()];
            for i in 0..tail.len() {
                blended[i] = ((1.0 - alpha) * (tail[i] as f32) + alpha * (head[i] as f32))
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
            merged_rgb.push(blended);
            merged_pcm.push(vec![0u8; frame_pcm_bytes]);
        }
    }

    RenderedClip {
        width,
        height,
        frames_rgb: merged_rgb,
        frames_pcm: merged_pcm,
    }
}

pub async fn start_http_server(state: Arc<NativeEngineState>, port: u16) -> Result<(), String> {
    let app = Router::new()
        .route("/api/avatar-live/status", get(handle_status))
        .route("/api/avatar-live/poster", get(handle_poster))
        .route("/api/avatar-live/portrait", post(handle_portrait))
        .route("/api/avatar-live/engine", post(handle_engine))
        .route("/api/avatar-live/voice", post(handle_voice))
        .route("/api/avatar-live/voice/clone", post(handle_voice_clone))
        .route("/api/avatar-live/voice/preview", post(handle_voice_preview))
        .route("/api/avatar-live/voice/save", post(handle_voice_save))
        .route("/api/avatar-live/llm/test", post(handle_llm_test))
        .route("/api/avatar-live/native-ws", get(handle_native_ws))
        .route("/api/tryon/status", get(handle_tryon_status))
        .route("/api/tryon/run", post(handle_tryon_run))
        .route("/api/tryon/live-ws", get(handle_tryon_live_ws))
        .route("/api/tryon/job/:job_id/:filename", get(handle_tryon_job_file))
        .route("/api/tryon/asset/:preset_id/:filename", get(handle_tryon_preset_asset))
        .route("/api/swap/status", get(handle_swap_status))
        .route("/api/swap/run", post(handle_swap_run))
        .route("/api/swap/job/:job_id/:filename", get(handle_swap_job_file))
        .route("/api/swap/asset/:preset_id/:filename", get(handle_swap_preset_asset))
        .layer(DefaultBodyLimit::max(256 * 1024 * 1024))
        .layer(CorsLayer::permissive())
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port))
        .await
        .map_err(|e| format!("Bind port {} failed: {}", port, e))?;
    axum::serve(listener, app)
        .await
        .map_err(|e| format!("HTTP server error: {}", e))
}

async fn handle_status(State(st): State<Arc<NativeEngineState>>) -> Json<StatusSnapshot> {
    Json(st.status_snapshot().await)
}

async fn handle_poster(State(st): State<Arc<NativeEngineState>>) -> Response {
    let p = st.portrait_png.read().await.clone();
    match tokio::fs::read(&p).await {
        Ok(bytes) => (
            [(header::CONTENT_TYPE, "image/png"), (header::CACHE_CONTROL, "no-store")],
            bytes,
        ).into_response(),
        Err(_) => (
            StatusCode::NOT_FOUND,
            [(header::CACHE_CONTROL, "no-store")],
            "Poster not found",
        ).into_response(),
    }
}

async fn handle_portrait(
    State(st): State<Arc<NativeEngineState>>,
    mut mp: Multipart,
) -> Response {
    let Ok(mut applied) = st.video_lease.try_lock() else {
        return (StatusCode::CONFLICT, "A call or portrait update is already active").into_response();
    };
    if !matches!(st.phase.read().await.as_str(), "ready" | "error") {
        return (StatusCode::CONFLICT, "Wait for the desktop to be ready and stop any active call").into_response();
    }
    let mut size = st.size.read().await.clone();
    let mut fit = st.fit.read().await.clone();
    let mut upload: Option<Vec<u8>> = None;
    loop {
        let field = match mp.next_field().await {
            Ok(Some(field)) => field,
            Ok(None) => break,
            Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        };
        match field.name().unwrap_or_default() {
            "size" => match field.text().await {
                Ok(v) => size = v,
                Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
            },
            "fit" => match field.text().await {
                Ok(v) => fit = v,
                Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
            },
            "portrait" => match field.bytes().await {
                Ok(v) if !v.is_empty() => upload = Some(v.to_vec()),
                Ok(_) => return (StatusCode::BAD_REQUEST, "Portrait file is empty").into_response(),
                Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
            },
            _ => {}
        }
    }

    if !matches!(fit.as_str(), "pad" | "crop") {
        return (StatusCode::BAD_REQUEST, "Unknown portrait fit").into_response();
    }
    // Validate the optional small weight before stopping a good CUDA process.
    let allow_upscale = size.ends_with("x2") && st.upscaler.available(&st.paths.model_root, true);
    if !available_sizes(allow_upscale).contains(&size.as_str()) {
        return (StatusCode::BAD_REQUEST, "This size needs a supported local preset and installed upscaler").into_response();
    }
    let (_, scale) = parse_size_preset(&size).expect("configured portrait size");
    let saved = st.paths.work_dir.join("applied_portrait.bin");
    let is_upload = upload.is_some();
    let src = match upload {
        Some(bytes) => bytes,
        None => match std::fs::read(&saved).or_else(|_| std::fs::read(&st.paths.image_path)) {
            Ok(bytes) => bytes,
            Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        },
    };

    let active_engine = st.video_engine.read().await.clone();
    let receipt = AppliedPortrait::new(&src, &size, &fit, st.engine_binary_ready(&active_engine));
    if applied.as_ref() == Some(&receipt) && st.can_reuse_portrait(&receipt).await {
        return Json(serde_json::json!({
            "size": size, "fit": fit, "phase": "ready", "unchanged": true
        })).into_response();
    }

    // Stage and validate geometry before changing any live state. A rejected
    // image must not poison the currently running model or its saved portrait.
    let revision = st.next_req_id.fetch_add(1, Ordering::Relaxed);
    let out_png = st.paths.work_dir.join(format!("portrait_fitted-{revision}.png"));
    let (aw, ah, ow, oh) = match fit_portrait(&src, &out_png, &size, &fit) {
        Ok(dims) => dims,
        Err(e) => {
            let _ = std::fs::remove_file(&out_png);
            return (StatusCode::BAD_REQUEST, e).into_response();
        }
    };

    *st.phase.write().await = "loading".to_string();
    *st.error.write().await = None;
    // Dropping NativeWorker synchronously kills and waits for the old PID.
    let restart_native = st.worker.lock().await.take().is_some();
    let worker = if receipt.native {
        match st.spawn_video(out_png.clone(), (aw, ah), scale).await {
            Ok(worker) => Some(worker),
            Err(e) => {
                let _ = std::fs::remove_file(&out_png);
                return st.recover_portrait(restart_native, e).await;
            }
        }
    } else { None };

    if is_upload {
        let scratch = st.paths.work_dir.join(format!("applied_portrait-{revision}.tmp"));
        if let Err(e) = std::fs::write(&scratch, &src).and_then(|_| std::fs::rename(&scratch, &saved)) {
            drop(worker);
            let _ = std::fs::remove_file(&scratch);
            let _ = std::fs::remove_file(&out_png);
            return st.recover_portrait(restart_native, format!("Could not save portrait: {e}")).await;
        }
    }
    let (width, height) = worker.as_ref().map(|w| (w.width, w.height)).unwrap_or((ow, oh));
    let native = worker.is_some();
    *st.idle_loop.write().await = None;
    *st.worker.lock().await = worker;
    *st.size.write().await = size.clone();
    *st.fit.write().await = fit.clone();
    *st.avatar_dims.write().await = (aw, ah);
    *st.output_dims.write().await = (width, height);
    let previous = std::mem::replace(&mut *st.portrait_png.write().await, out_png.clone());
    if previous != out_png && previous.parent() == Some(st.paths.work_dir.as_path()) {
        let _ = std::fs::remove_file(previous);
    }

    if native {
        *st.phase.write().await = "generating_idle".to_string();
        match st.generate_idle_loop(width, height).await {
            Ok(idle) => *st.idle_loop.write().await = Some(idle),
            Err(e) => st.log(format!("Idle animation unavailable; using the applied portrait: {e}")).await,
        }
    }
    *applied = Some(receipt);
    *st.phase.write().await = "ready".to_string();
    Json(serde_json::json!({
        "size": size, "fit": fit, "phase": "ready", "unchanged": false
    })).into_response()
}

#[derive(Deserialize)]
struct EngineSwitchReq {
    engine: String,
}

async fn handle_engine(
    State(st): State<Arc<NativeEngineState>>,
    Json(req): Json<EngineSwitchReq>,
) -> Response {
    let target = req.engine.trim().to_string();
    let catalog = st.video_engine_catalog();
    let Some(entry) = catalog.iter().find(|item| item.key == target) else {
        return (StatusCode::BAD_REQUEST, format!("Unsupported video engine: {target}")).into_response();
    };
    if !entry.available {
        let detail = entry
            .reason
            .clone()
            .unwrap_or_else(|| format!("Video engine '{target}' is not available"));
        return (StatusCode::BAD_REQUEST, detail).into_response();
    }

    let Ok(mut applied) = st.video_lease.try_lock() else {
        return (StatusCode::CONFLICT, "A call or portrait update is already active").into_response();
    };
    if !matches!(st.phase.read().await.as_str(), "ready" | "error") {
        return (StatusCode::CONFLICT, "Wait for the desktop to be ready and stop any active call").into_response();
    }

    let previous_engine = st.video_engine.read().await.clone();
    if previous_engine == target && st.phase.read().await.as_str() == "ready" {
        let alive = st.worker.lock().await.as_mut().is_some_and(|w| w.is_alive());
        if alive {
            return Json(serde_json::json!({
                "video_engine": target,
                "phase": "ready",
                "unchanged": true
            }))
            .into_response();
        }
    }

    let portrait_png = st.portrait_png.read().await.clone();
    let dims = *st.avatar_dims.read().await;
    let size = st.size.read().await.clone();
    let fit = st.fit.read().await.clone();
    let scale = parse_size_preset(&size).map(|(_, s)| s).unwrap_or(1);

    st.log(format!("Switching avatar video engine: {previous_engine} -> {target}")).await;
    *st.phase.write().await = "loading".to_string();
    *st.error.write().await = None;
    let had_worker = st.worker.lock().await.take().is_some();

    let worker = match st.spawn_video_for(&target, portrait_png.clone(), dims, scale).await {
        Ok(w) => w,
        Err(err) => {
            *st.video_engine.write().await = previous_engine;
            return st.recover_portrait(had_worker, err).await;
        }
    };

    let (width, height) = (worker.width, worker.height);
    *st.video_engine.write().await = target.clone();
    *st.output_dims.write().await = (width, height);
    *st.idle_loop.write().await = None;
    *st.worker.lock().await = Some(worker);

    *st.phase.write().await = "generating_idle".to_string();
    match st.generate_idle_loop(width, height).await {
        Ok(idle) => *st.idle_loop.write().await = Some(idle),
        Err(e) => st.log(format!("Idle animation unavailable after switching to {target}: {e}")).await,
    }
    if let Ok(src) = std::fs::read(st.paths.work_dir.join("applied_portrait.bin"))
        .or_else(|_| std::fs::read(&st.paths.image_path))
    {
        *applied = Some(AppliedPortrait::new(&src, &size, &fit, true));
    }
    *st.phase.write().await = "ready".to_string();
    st.log(format!("Switched avatar video engine to {target}.")).await;
    Json(serde_json::json!({
        "video_engine": target,
        "phase": "ready",
        "unchanged": false
    }))
    .into_response()
}

#[derive(Deserialize)]
struct VoiceSwitchReq {
    voice: String,
}

async fn handle_voice(
    State(st): State<Arc<NativeEngineState>>,
    Json(req): Json<VoiceSwitchReq>,
) -> Response {
    *st.current_voice.write().await = req.voice.clone();
    Json(serde_json::json!({ "voice": req.voice, "phase": "ready" })).into_response()
}

fn decode_audio_to_stereo_48k(bytes: &[u8]) -> Result<Vec<f32>, String> {
    crate::tts::decode_audio_to_stereo_48k(bytes)
}

async fn handle_voice_clone(
    State(st): State<Arc<NativeEngineState>>,
    mut mp: Multipart,
) -> Response {
    let mut audio_bytes: Option<Vec<u8>> = None;
    while let Ok(Some(field)) = mp.next_field().await {
        if field.name() == Some("audio") {
            if let Ok(b) = field.bytes().await {
                audio_bytes = Some(b.to_vec());
            }
        }
    }

    let raw = match audio_bytes {
        Some(b) => b,
        None => return (StatusCode::BAD_REQUEST, "Missing audio field").into_response(),
    };
    let stereo = match decode_audio_to_stereo_48k(&raw) {
        Ok(s) => s,
        Err(e) => return (StatusCode::BAD_REQUEST, e).into_response(),
    };

    let duration_s = (stereo.len() / 2) as f64 / (TTS_SAMPLE_RATE as f64);
    let mut tts_guard = st.tts.lock().await;
    let tts = match tts_guard.as_mut() {
        Some(t) => t,
        None => return (StatusCode::SERVICE_UNAVAILABLE, "TTS not loaded").into_response(),
    };
    let codes = match tts.encode_reference(&stereo) {
        Ok(c) => c,
        Err(e) => return (StatusCode::BAD_REQUEST, e).into_response(),
    };
    let frames = codes.len();
    let clone_id = format!("clone_{}", st.next_req_id.fetch_add(1, Ordering::Relaxed));
    st.clone_drafts.lock().await.insert(
        clone_id.clone(),
        CloneDraft {
            codes,
            duration_s,
        },
    );

    Json(serde_json::json!({
        "clone_id": clone_id,
        "frames": frames,
        "duration_s": duration_s
    }))
    .into_response()
}

#[derive(Deserialize)]
struct PreviewReq {
    clone_id: String,
    text: String,
}

async fn handle_voice_preview(
    State(st): State<Arc<NativeEngineState>>,
    Json(req): Json<PreviewReq>,
) -> Response {
    let codes = {
        let drafts = st.clone_drafts.lock().await;
        match drafts.get(&req.clone_id) {
            Some(d) => d.codes.clone(),
            None => return (StatusCode::NOT_FOUND, "Draft not found").into_response(),
        }
    };

    let mut tts_guard = st.tts.lock().await;
    let tts = match tts_guard.as_mut() {
        Some(t) => t,
        None => return (StatusCode::SERVICE_UNAVAILABLE, "TTS not loaded").into_response(),
    };

    let pcm = match tts.synthesize_with_codes(&req.text, &codes) {
        Ok(p) => p,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e).into_response(),
    };

    match encode_wav_stereo_48k(&pcm) {
        Ok(wav) => ([(header::CONTENT_TYPE, "audio/wav")], wav).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e).into_response(),
    }
}

#[derive(Deserialize)]
struct SaveVoiceReq {
    clone_id: String,
    name: String,
}

async fn handle_voice_save(
    State(st): State<Arc<NativeEngineState>>,
    Json(req): Json<SaveVoiceReq>,
) -> Response {
    let draft = st.clone_drafts.lock().await.remove(&req.clone_id);
    let Some(d) = draft else {
        return (StatusCode::NOT_FOUND, "Draft not found").into_response();
    };
    let voice_id = format!(
        "custom_{}",
        req.name
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == '_' || *c == '-')
            .collect::<String>()
            .to_lowercase()
    );
    let mut tts_guard = st.tts.lock().await;
    let Some(tts) = tts_guard.as_mut() else {
        return (StatusCode::SERVICE_UNAVAILABLE, "TTS not loaded").into_response();
    };

    match tts.save_custom_voice(voice_id.clone(), req.name, d.codes) {
        Ok(_) => {
            *st.current_voice.write().await = voice_id.clone();
            let voices = tts.list_voices();
            Json(serde_json::json!({
                "voice": voice_id,
                "voices": voices,
                "phase": "ready"
            }))
            .into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e).into_response(),
    }
}

async fn handle_llm_test(Json(cfg): Json<DialogueConfig>) -> Response {
    match test_llm_connection(&cfg).await {
        Ok((reply, ms)) => Json(serde_json::json!({
            "reply": reply,
            "milliseconds": ms
        }))
        .into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, e).into_response(),
    }
}

fn clean_win_path(p: &Path) -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        let s = p.to_string_lossy();
        if let Some(stripped) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(stripped);
        }
    }
    p.to_path_buf()
}

fn resolve_ffmpeg_exe_for(st: &NativeEngineState) -> String {
    let exe_name = if cfg!(target_os = "windows") { "ffmpeg.exe" } else { "ffmpeg" };
    for bin in [
        st.paths.wearact_engine_path.as_ref(),
        st.paths.loxi_engine_path.as_ref(),
        st.paths.h3_engine_path.as_ref(),
        Some(&st.paths.engine_path),
    ]
    .into_iter()
    .flatten()
    {
        if let Some(dir) = bin.parent() {
            let bundled = clean_win_path(&dir.join(exe_name));
            if bundled.is_file() {
                return bundled.to_string_lossy().to_string();
            }
        }
    }
    resolve_ffmpeg_exe()
}

fn resolve_ffmpeg_exe() -> String {
    if let Some(env_ff) = std::env::var_os("FFMPEG_PATH").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(env_ff);
        if p.is_file() {
            return p.to_string_lossy().to_string();
        }
    }
    #[cfg(target_os = "windows")]
    {
        let win_default = Path::new(r"C:\ffmpeg\bin\ffmpeg.exe");
        if win_default.is_file() {
            return win_default.to_string_lossy().to_string();
        }
    }
    #[cfg(target_os = "macos")]
    {
        for cand in ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"] {
            if Path::new(cand).is_file() {
                return cand.to_string();
            }
        }
    }
    "ffmpeg".to_string()
}

fn new_video_edit_job_id(st: &NativeEngineState) -> String {
    let seq = st.next_req_id.fetch_add(1, Ordering::Relaxed);
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    format!("{:08x}{:04x}", (ts & 0xffff_ffff) as u32, (seq & 0xffff) as u16)
}

fn is_valid_job_id(id: &str) -> bool {
    id.len() == 12 && id.bytes().all(|b| b.is_ascii_hexdigit())
}

fn parse_summary_json(stdout: &str, marker: &str) -> serde_json::Value {
    if let Some(pos) = stdout.find(marker) {
        let tail = &stdout[pos + marker.len()..];
        if let (Some(lbrace), Some(rbrace)) = (tail.find('{'), tail.rfind('}')) {
            if rbrace > lbrace {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&tail[lbrace..=rbrace]) {
                    return val;
                }
            }
        }
    }
    serde_json::json!({})
}

fn parse_vsr_scale(fields: &HashMap<String, String>) -> u32 {
    if let Some(vsr) = fields.get("vsr").map(|s| s.trim()) {
        if vsr == "nanovsr-4x" || vsr == "4x" {
            return 4;
        }
        if vsr == "nanovsr-2x" || vsr == "2x" {
            return 2;
        }
    }
    if let Some(up) = fields.get("upscale").and_then(|s| s.trim().parse::<u32>().ok()) {
        if up == 2 || up == 4 {
            return up;
        }
    }
    1
}

async fn apply_nanovsr_to_mp4(
    st: &NativeEngineState,
    mp4_path: &Path,
    job_dir: &Path,
    width: u32,
    height: u32,
    frames: u32,
    fps: f64,
    scale: u32,
) -> Result<(u32, u32), String> {
    let Some(vsr_bin) = st.paths.nanovsr_engine_path.as_ref().filter(|p| p.is_file()) else {
        return Err("nanovsr_upscale binary not found".into());
    };
    let ckpt = st
        .paths
        .model_root
        .join("upscale_models")
        .join("nanovsr_644k_x4.safetensors");
    if !ckpt.is_file() {
        return Err("nanovsr_644k_x4.safetensors not found".into());
    }
    let ffmpeg = resolve_ffmpeg_exe_for(st);
    let in_rgb = job_dir.join("vsr_in.rgb");
    let out_rgb = job_dir.join("vsr_out.rgb");
    let sr_mp4 = job_dir.join("output_sr.mp4");

    let mut dec = tokio::process::Command::new(&ffmpeg);
    dec.args([
        "-y",
        "-v",
        "error",
        "-i",
        &mp4_path.to_string_lossy(),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        &in_rgb.to_string_lossy(),
    ]);
    #[cfg(target_os = "windows")]
    dec.creation_flags(0x08000000);
    let dec_out = dec.output().await.map_err(|e| format!("ffmpeg decode for VSR failed: {e}"))?;
    if !dec_out.status.success() {
        return Err(format!(
            "ffmpeg decode for VSR failed: {}",
            String::from_utf8_lossy(&dec_out.stderr)
        ));
    }

    let frame_bytes = (width as u64) * (height as u64) * 3;
    let actual_frames = std::fs::metadata(&in_rgb)
        .map(|m| (m.len() / frame_bytes.max(1)) as u32)
        .unwrap_or(frames)
        .max(1);

    let mut vsr = tokio::process::Command::new(vsr_bin);
    if vsr_bin.file_name().and_then(|s| s.to_str()).is_some_and(|n| n == "locavatar-mlx") {
        vsr.arg("nanovsr_upscale");
    }
    vsr.arg(&ckpt)
        .arg(&in_rgb)
        .arg(&out_rgb)
        .arg(width.to_string())
        .arg(height.to_string())
        .arg(actual_frames.to_string())
        .arg(scale.to_string())
        .arg("12");
    if let Some(engine_dir) = vsr_bin.parent() {
        let mut paths = vec![engine_dir.to_path_buf()];
        #[cfg(target_os = "macos")]
        {
            paths.push(Path::new("/opt/homebrew/bin").to_path_buf());
            paths.push(Path::new("/usr/local/bin").to_path_buf());
        }
        if let Some(existing) = std::env::var_os("PATH") {
            paths.extend(std::env::split_paths(&existing));
        }
        if let Ok(joined) = std::env::join_paths(paths) {
            vsr.env("PATH", joined);
        }
        let tensile_dir = engine_dir.join("rocblas").join("library");
        if tensile_dir.is_dir() {
            vsr.env("ROCBLAS_TENSILE_LIBPATH", tensile_dir);
        }
    }
    #[cfg(target_os = "windows")]
    vsr.creation_flags(0x08000000);
    let vsr_out = vsr.output().await.map_err(|e| format!("nanovsr_upscale failed: {e}"))?;
    if !vsr_out.status.success() || !out_rgb.is_file() {
        let _ = std::fs::remove_file(&in_rgb);
        let _ = std::fs::remove_file(&out_rgb);
        return Err(format!(
            "nanovsr_upscale failed: {}",
            String::from_utf8_lossy(&vsr_out.stderr)
        ));
    }

    let out_w = width * scale;
    let out_h = height * scale;
    let mut enc = tokio::process::Command::new(&ffmpeg);
    enc.args([
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        &format!("{out_w}x{out_h}"),
        "-r",
        &format!("{fps:.2}"),
        "-i",
        &out_rgb.to_string_lossy(),
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        &sr_mp4.to_string_lossy(),
    ]);
    #[cfg(target_os = "windows")]
    enc.creation_flags(0x08000000);
    let enc_out = enc.output().await.map_err(|e| format!("ffmpeg encode for VSR failed: {e}"))?;
    let _ = std::fs::remove_file(&in_rgb);
    let _ = std::fs::remove_file(&out_rgb);
    if !enc_out.status.success() || !sr_mp4.is_file() {
        return Err(format!(
            "ffmpeg encode for VSR failed: {}",
            String::from_utf8_lossy(&enc_out.stderr)
        ));
    }
    std::fs::rename(&sr_mp4, mp4_path).map_err(|e| format!("replace VSR mp4 failed: {e}"))?;
    Ok((out_w, out_h))
}

async fn serve_job_artifact(path: PathBuf) -> Response {
    let content_type = match path.extension().and_then(|s| s.to_str()) {
        Some("mp4") => "video/mp4",
        Some("png") => "image/png",
        Some("jpg") | Some("jpeg") => "image/jpeg",
        _ => "application/octet-stream",
    };
    match tokio::fs::read(&path).await {
        Ok(bytes) => (
            [
                (header::CONTENT_TYPE, content_type),
                (header::CACHE_CONTROL, "no-store"),
            ],
            bytes,
        )
            .into_response(),
        Err(_) => (StatusCode::NOT_FOUND, "Job artifact not found").into_response(),
    }
}

fn is_valid_preset_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn preset_ref_file(dir: &Path) -> Option<PathBuf> {
    let png = dir.join("reference.png");
    if png.is_file() {
        return Some(png);
    }
    let jpg = dir.join("reference.jpg");
    if jpg.is_file() {
        return Some(jpg);
    }
    None
}

fn list_tryon_presets(st: &NativeEngineState) -> Vec<serde_json::Value> {
    let Some(base) = st.paths.presets_dir.as_ref().map(|d| d.join("tryon")) else {
        return Vec::new();
    };
    let Ok(rd) = std::fs::read_dir(&base) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    dirs.sort();
    let mut out = Vec::new();
    for dir in dirs {
        let Some(id) = dir.file_name().and_then(|s| s.to_str()).map(String::from) else {
            continue;
        };
        if !is_valid_preset_id(&id) {
            continue;
        }
        let in_mp4 = dir.join("input.mp4");
        let Some(ref_img) = preset_ref_file(&dir) else {
            continue;
        };
        if !in_mp4.is_file() {
            continue;
        }
        let ref_name = ref_img.file_name().and_then(|s| s.to_str()).unwrap_or("reference.png");
        let meta: serde_json::Value = std::fs::read_to_string(dir.join("meta.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_else(|| serde_json::json!({}));
        out.push(serde_json::json!({
            "id": id,
            "title_zh": meta.get("title_zh").and_then(|v| v.as_str()).unwrap_or(&id),
            "title_en": meta.get("title_en").and_then(|v| v.as_str()).unwrap_or(&id),
            "tag": meta.get("tag").and_then(|v| v.as_str()).unwrap_or("Built-in"),
            "prompt_en": meta.get("prompt_en").and_then(|v| v.as_str()).unwrap_or(""),
            "prompt_zh": meta.get("prompt_zh").and_then(|v| v.as_str()).unwrap_or(""),
            "input_url": format!("/api/tryon/asset/{id}/input.mp4"),
            "garment_url": format!("/api/tryon/asset/{id}/{ref_name}"),
            "cached_output_url": null,
            "cached_metrics": null,
            "has_cond": dir.join("cond.safetensors").is_file()
        }));
    }
    out
}

fn list_swap_presets(st: &NativeEngineState) -> Vec<serde_json::Value> {
    let Some(base) = st.paths.presets_dir.as_ref().map(|d| d.join("swap")) else {
        return Vec::new();
    };
    let Ok(rd) = std::fs::read_dir(&base) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    dirs.sort();
    let mut out = Vec::new();
    for dir in dirs {
        let Some(id) = dir.file_name().and_then(|s| s.to_str()).map(String::from) else {
            continue;
        };
        if !is_valid_preset_id(&id) {
            continue;
        }
        let in_mp4 = dir.join("input.mp4");
        let Some(ref_img) = preset_ref_file(&dir) else {
            continue;
        };
        if !in_mp4.is_file() {
            continue;
        }
        let ref_name = ref_img.file_name().and_then(|s| s.to_str()).unwrap_or("reference.png");
        let meta: serde_json::Value = std::fs::read_to_string(dir.join("meta.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_else(|| serde_json::json!({}));
        out.push(serde_json::json!({
            "id": id,
            "title_zh": meta.get("title_zh").and_then(|v| v.as_str()).unwrap_or(&id),
            "title_en": meta.get("title_en").and_then(|v| v.as_str()).unwrap_or(&id),
            "tag": meta.get("tag").and_then(|v| v.as_str()).unwrap_or("Built-in"),
            "input_url": format!("/api/swap/asset/{id}/input.mp4"),
            "ref_url": format!("/api/swap/asset/{id}/{ref_name}"),
            "cached_outputs": {},
            "cached_metrics": {}
        }));
    }
    out
}

async fn handle_tryon_preset_asset(
    State(st): State<Arc<NativeEngineState>>,
    AxumPath((preset_id, filename)): AxumPath<(String, String)>,
) -> Response {
    if !is_valid_preset_id(&preset_id)
        || !matches!(filename.as_str(), "input.mp4" | "reference.png" | "reference.jpg")
    {
        return (StatusCode::NOT_FOUND, "Not found").into_response();
    }
    let Some(base) = st.paths.presets_dir.as_ref() else {
        return (StatusCode::NOT_FOUND, "Not found").into_response();
    };
    serve_job_artifact(base.join("tryon").join(preset_id).join(filename)).await
}

async fn handle_swap_preset_asset(
    State(st): State<Arc<NativeEngineState>>,
    AxumPath((preset_id, filename)): AxumPath<(String, String)>,
) -> Response {
    if !is_valid_preset_id(&preset_id)
        || !matches!(filename.as_str(), "input.mp4" | "reference.png" | "reference.jpg")
    {
        return (StatusCode::NOT_FOUND, "Not found").into_response();
    }
    let Some(base) = st.paths.presets_dir.as_ref() else {
        return (StatusCode::NOT_FOUND, "Not found").into_response();
    };
    serve_job_artifact(base.join("swap").join(preset_id).join(filename)).await
}

async fn handle_tryon_job_file(
    State(st): State<Arc<NativeEngineState>>,
    AxumPath((job_id, filename)): AxumPath<(String, String)>,
) -> Response {
    if !is_valid_job_id(&job_id) || !matches!(filename.as_str(), "input.mp4" | "garment.png" | "output.mp4") {
        return (StatusCode::NOT_FOUND, "Not found").into_response();
    }
    let path = st.paths.work_dir.join("tryon_jobs").join(job_id).join(filename);
    serve_job_artifact(path).await
}

async fn handle_swap_job_file(
    State(st): State<Arc<NativeEngineState>>,
    AxumPath((job_id, filename)): AxumPath<(String, String)>,
) -> Response {
    if !is_valid_job_id(&job_id) || !matches!(filename.as_str(), "input.mp4" | "ref.png" | "output.mp4") {
        return (StatusCode::NOT_FOUND, "Not found").into_response();
    }
    let path = st.paths.work_dir.join("swap_jobs").join(job_id).join(filename);
    serve_job_artifact(path).await
}

async fn handle_tryon_status(State(st): State<Arc<NativeEngineState>>) -> Response {
    let available = st.wearact_ready();
    let vsr_available = st.video_edit_vsr_available();
    let last_metrics = st.tryon_last_metrics.read().await.clone();
    Json(serde_json::json!({
        "available": available,
        "busy": st.tryon_busy.load(Ordering::Relaxed),
        "engine_name": if cfg!(target_os = "macos") {
            "WearAct-480p (Swift MLX Q4 + LightVAE)"
        } else {
            "WearAct-480p (FP8 + LightVAE)"
        },
        "models": [
            {
                "id": "wearact-480p",
                "name": if cfg!(target_os = "macos") {
                    "WearAct-480p (Swift MLX Q4 + LightVAE)"
                } else {
                    "WearAct-480p (FP8 + LightVAE)"
                },
                "available": available
            }
        ],
        "resolutions": ["480x832", "384x672", "320x576"],
        "default_resolution": "480x832",
        "vsr_available": vsr_available,
        "live_stream_available": available && !cfg!(target_os = "macos"),
        "repo_url": "https://github.com/locraftapp/locavatar",
        "hf_model_url": "https://huggingface.co/locraftapp/wearact-480p-fp8",
        "presets": list_tryon_presets(&st),
        "last_metrics": last_metrics
    }))
    .into_response()
}

async fn handle_tryon_run(
    State(st): State<Arc<NativeEngineState>>,
    req: Request,
) -> Response {
    if !st.wearact_ready() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            "WearAct-480p native engine or model weights are not installed. Download WearAct-480p in Settings → Models.",
        )
            .into_response();
    }

    let mut mp = match Multipart::from_request(req, &st).await {
        Ok(mp) => mp,
        Err(e) => return (StatusCode::BAD_REQUEST, format!("Invalid multipart body: {e}")).into_response(),
    };

    let mut fields: HashMap<String, String> = HashMap::new();
    let mut video_bytes: Option<Vec<u8>> = None;
    let mut garment_bytes: Option<Vec<u8>> = None;
    while let Ok(Some(field)) = mp.next_field().await {
        let name = field.name().unwrap_or_default().to_string();
        if name == "video" {
            if let Ok(b) = field.bytes().await {
                if !b.is_empty() {
                    video_bytes = Some(b.to_vec());
                }
            }
        } else if name == "garment" {
            if let Ok(b) = field.bytes().await {
                if !b.is_empty() {
                    garment_bytes = Some(b.to_vec());
                }
            }
        } else if let Ok(v) = field.text().await {
            fields.insert(name, v.trim().to_string());
        }
    }

    let preset_id = fields.get("preset_id").map(String::as_str).unwrap_or("").trim();
    let garment_preset_id = fields
        .get("garment_preset_id")
        .map(String::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(preset_id)
        .trim();

    if video_bytes.is_none() && is_valid_preset_id(preset_id) {
        if let Some(base) = st.paths.presets_dir.as_ref() {
            let p = base.join("tryon").join(preset_id).join("input.mp4");
            if let Ok(b) = std::fs::read(&p) {
                if !b.is_empty() {
                    video_bytes = Some(b);
                }
            }
        }
    }
    if garment_bytes.is_none() && is_valid_preset_id(garment_preset_id) {
        if let Some(base) = st.paths.presets_dir.as_ref() {
            let dir = base.join("tryon").join(garment_preset_id);
            if let Some(ref_p) = preset_ref_file(&dir) {
                if let Ok(b) = std::fs::read(&ref_p) {
                    if !b.is_empty() {
                        garment_bytes = Some(b);
                    }
                }
            }
        }
    }

    let Some(video_bytes) = video_bytes else {
        return (StatusCode::BAD_REQUEST, "Missing driving video upload ('video')").into_response();
    };
    let Some(garment_bytes) = garment_bytes else {
        return (StatusCode::BAD_REQUEST, "Missing garment image upload ('garment')").into_response();
    };

    let resolution = fields.get("resolution").map(String::as_str).unwrap_or("480x832");
    let (width, height): (u32, u32) = match resolution {
        "384x672" => (384, 672),
        "320x576" => (320, 576),
        _ => (480, 832),
    };
    let max_frames: u32 = fields
        .get("max_frames")
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(61)
        .clamp(13, 330);
    let vsr_scale = parse_vsr_scale(&fields);

    let Ok(_lease) = st.video_lease.try_lock() else {
        return (StatusCode::CONFLICT, "Another GPU job or avatar call is currently active").into_response();
    };

    let job_id = new_video_edit_job_id(&st);
    let job_dir = st.paths.work_dir.join("tryon_jobs").join(&job_id);
    if let Err(e) = std::fs::create_dir_all(&job_dir) {
        return (StatusCode::INTERNAL_SERVER_ERROR, format!("Create tryon job dir failed: {e}")).into_response();
    }
    let in_video = job_dir.join("input.mp4");
    let in_garment = job_dir.join("garment.png");
    let out_mp4 = job_dir.join("output.mp4");
    if let Err(e) = std::fs::write(&in_video, &video_bytes) {
        return (StatusCode::INTERNAL_SERVER_ERROR, format!("Write input video failed: {e}")).into_response();
    }
    if let Err(e) = std::fs::write(&in_garment, &garment_bytes) {
        return (StatusCode::INTERNAL_SERVER_ERROR, format!("Write garment image failed: {e}")).into_response();
    }

    // Release any resident Live Avatar GPU worker so the 29 GiB APU stays safely under budget.
    if st.worker.lock().await.take().is_some() {
        st.log("[tryon] Unloaded live avatar worker to free GPU memory for WearAct-480p.").await;
    }

    st.tryon_busy.store(true, Ordering::Relaxed);
    let wearact_bin = st.paths.wearact_engine_path.clone().expect("wearact_ready checked");
    let root = &st.paths.wearact_model_root;
    let dit_p = [
        "wearact-480p-mlx-int4-g64.safetensors",
        "wearact-480p-mlx-int8-g64.safetensors",
        "wearact-480p-fp8-e4m3.safetensors",
    ]
    .iter()
    .map(|f| root.join(f))
    .find(|p| p.is_file())
    .unwrap_or_else(|| root.join("wearact-480p-fp8-e4m3.safetensors"));
    let enc_p = root.join("wan22_vae_encoder_bf16.safetensors");
    let dec_p = root.join("lightvae_wan22_64ch_decoder.safetensors");
    let preset_cond_p = st.paths.presets_dir.as_ref().and_then(|base| {
        let id = if is_valid_preset_id(garment_preset_id) {
            garment_preset_id
        } else {
            preset_id
        };
        if is_valid_preset_id(id) {
            let cand = base.join("tryon").join(id).join("cond.safetensors");
            cand.is_file().then_some(cand)
        } else {
            None
        }
    });
    let cond_p = preset_cond_p.unwrap_or_else(|| root.join("default_cond.safetensors"));

    let mut cmd = tokio::process::Command::new(&wearact_bin);
    if wearact_bin.file_name().and_then(|s| s.to_str()).is_some_and(|n| n == "locavatar-mlx") {
        cmd.arg("wearact_native");
    }
    if let Some(engine_dir) = wearact_bin.parent() {
        let mut paths = vec![engine_dir.to_path_buf()];
        #[cfg(target_os = "macos")]
        {
            paths.push(Path::new("/opt/homebrew/bin").to_path_buf());
            paths.push(Path::new("/usr/local/bin").to_path_buf());
        }
        if let Some(existing) = std::env::var_os("PATH") {
            paths.extend(std::env::split_paths(&existing));
        }
        if let Ok(joined) = std::env::join_paths(paths) {
            cmd.env("PATH", joined);
        }
    }
    cmd.arg("--dit")
        .arg(&dit_p)
        .arg("--vae-enc")
        .arg(&enc_p)
        .arg("--vae-dec")
        .arg(&dec_p)
        .arg("--input-video")
        .arg(&in_video)
        .arg("--ref-image")
        .arg(&in_garment)
        .arg("--width")
        .arg(width.to_string())
        .arg("--height")
        .arg(height.to_string())
        .arg("--max-frames")
        .arg(max_frames.to_string())
        .arg("--out-mp4")
        .arg(&out_mp4);
    if cond_p.is_file() {
        cmd.arg("--cond").arg(&cond_p);
    }
    cmd.env("FFMPEG_PATH", resolve_ffmpeg_exe_for(&st));
    #[cfg(target_os = "windows")]
    cmd.creation_flags(0x08000000);

    st.log(format!("[tryon] Running wearact_native ({width}x{height}, max_frames={max_frames}, vsr={vsr_scale}x)")).await;
    let output = cmd.output().await;
    let output = match output {
        Ok(o) => o,
        Err(e) => {
            st.tryon_busy.store(false, Ordering::Relaxed);
            return (StatusCode::INTERNAL_SERVER_ERROR, format!("Failed to spawn wearact_native: {e}")).into_response();
        }
    };
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    if !output.status.success() || !out_mp4.is_file() {
        st.tryon_busy.store(false, Ordering::Relaxed);
        let tail = stderr.chars().rev().take(600).collect::<String>().chars().rev().collect::<String>();
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("wearact_native failed ({:?}): {tail}", output.status.code()),
        )
            .into_response();
    }

    let mut metrics = parse_summary_json(&stdout, "=== NATIVE C++/HIP SUMMARY ===");
    if metrics.as_object().is_none_or(|m| m.is_empty()) {
        metrics = parse_summary_json(&stdout, "=== NATIVE C++/CUDA SUMMARY ===");
    }
    let frames = metrics.get("frames").and_then(|v| v.as_u64()).unwrap_or(max_frames as u64) as u32;
    let mut final_w = width;
    let mut final_h = height;

    if vsr_scale > 1 && st.video_edit_vsr_available() {
        match apply_nanovsr_to_mp4(&st, &out_mp4, &job_dir, width, height, frames, 22.0, vsr_scale).await {
            Ok((uw, uh)) => {
                final_w = uw;
                final_h = uh;
            }
            Err(e) => {
                st.log(format!("[tryon] NanoVSR {vsr_scale}x skipped: {e}")).await;
            }
        }
    }

    if let Some(obj) = metrics.as_object_mut() {
        obj.insert("width".into(), serde_json::json!(final_w));
        obj.insert("height".into(), serde_json::json!(final_h));
    }
    *st.tryon_last_metrics.write().await = Some(metrics.clone());
    st.tryon_busy.store(false, Ordering::Relaxed);

    Json(serde_json::json!({
        "job_id": job_id,
        "cached": false,
        "input_url": format!("/api/tryon/job/{job_id}/input.mp4"),
        "garment_url": format!("/api/tryon/job/{job_id}/garment.png"),
        "output_url": format!("/api/tryon/job/{job_id}/output.mp4"),
        "metrics": metrics
    }))
    .into_response()
}

const WEARACT_LIVE_MAGIC: u32 = 0x5741_4354; // "WACT"
const WEARACT_CMD_CHUNK: u32 = 1;
const WEARACT_CMD_RESET: u32 = 2;
const WEARACT_CMD_QUIT: u32 = 3;

enum WearActLiveCmd {
    Chunk { num_frames: u32, rgb: Vec<u8> },
    Reset { ref_rgb: Option<Vec<u8>> },
    Quit,
}

enum WearActLiveResp {
    Chunk {
        chunk_idx: u32,
        num_frames: u32,
        wall_ms_x10: u32,
        vram_mib: u32,
        rgb: Vec<u8>,
    },
    ResetAck { vram_mib: u32 },
    Error(String),
}

fn letterbox_image_to_rgb24(bytes: &[u8], w: u32, h: u32) -> Result<Vec<u8>, String> {
    let img = image::load_from_memory(bytes).map_err(|e| format!("Invalid garment image: {e}"))?;
    let resized = img.resize(w, h, image::imageops::FilterType::Triangle).to_rgb8();
    let (rw, rh) = resized.dimensions();
    let mut canvas = vec![0u8; (w as usize) * (h as usize) * 3];
    let ox = (w.saturating_sub(rw)) / 2;
    let oy = (h.saturating_sub(rh)) / 2;
    for y in 0..rh {
        let src_row = (y as usize) * (rw as usize) * 3;
        let dst_row = ((oy + y) as usize) * (w as usize) * 3 + (ox as usize) * 3;
        let len = (rw as usize) * 3;
        canvas[dst_row..dst_row + len].copy_from_slice(&resized.as_raw()[src_row..src_row + len]);
    }
    Ok(canvas)
}

async fn handle_tryon_live_ws(
    ws: WebSocketUpgrade,
    State(st): State<Arc<NativeEngineState>>,
) -> Response {
    if !st.wearact_ready() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            "WearAct-480p native engine or weights are not installed.",
        )
            .into_response();
    }
    let Ok(lease) = st.video_lease.clone().try_lock_owned() else {
        return (StatusCode::CONFLICT, "Another GPU job or avatar call is currently active").into_response();
    };
    ws.on_upgrade(move |socket| async move {
        let _lease = lease;
        st.tryon_busy.store(true, Ordering::Relaxed);
        run_tryon_live_ws(socket, st.clone()).await;
        st.tryon_busy.store(false, Ordering::Relaxed);
    })
}

async fn run_tryon_live_ws(socket: WebSocket, st: Arc<NativeEngineState>) {
    let (mut ws_tx, mut ws_rx) = socket.split();
    let (out_tx, mut out_rx) = mpsc::channel::<Message>(16);
    let send_task = tokio::spawn(async move {
        while let Some(msg) = out_rx.recv().await {
            if ws_tx.send(msg).await.is_err() {
                break;
            }
        }
    });

    // Release resident Live Avatar worker so 16-24 GB GPUs stay well within VRAM budget.
    if st.worker.lock().await.take().is_some() {
        st.log("[tryon-live] Unloaded live avatar worker to free VRAM for WearAct streaming.").await;
    }

    let mut pending_garment: Option<Vec<u8>> = None;
    let mut start_cfg: Option<(String, String)> = None; // (resolution, garment_preset_id)

    // Phase 1: wait for optional binary garment (0x03) + JSON start message.
    while let Some(Ok(msg)) = ws_rx.next().await {
        match msg {
            Message::Binary(b) if b.len() > 1 && b[0] == 0x03 => {
                pending_garment = Some(b[1..].to_vec());
            }
            Message::Text(txt) => {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                    if v.get("type").and_then(|t| t.as_str()) == Some("start") {
                        let res = v
                            .get("resolution")
                            .and_then(|s| s.as_str())
                            .unwrap_or("480x832")
                            .to_string();
                        let preset_id = v
                            .get("garment_preset_id")
                            .and_then(|s| s.as_str())
                            .unwrap_or("")
                            .trim()
                            .to_string();
                        start_cfg = Some((res, preset_id));
                        break;
                    } else if v.get("type").and_then(|t| t.as_str()) == Some("stop") {
                        drop(out_tx);
                        let _ = send_task.await;
                        return;
                    }
                }
            }
            Message::Close(_) => {
                drop(out_tx);
                let _ = send_task.await;
                return;
            }
            _ => {}
        }
    }

    let Some((resolution, garment_preset_id)) = start_cfg else {
        drop(out_tx);
        let _ = send_task.await;
        return;
    };

    let (width, height): (u32, u32) = match resolution.as_str() {
        "384x672" => (384, 672),
        "320x576" => (320, 576),
        _ => (480, 832),
    };

    let preset_dir_for = |pid: &str| -> Option<PathBuf> {
        if is_valid_preset_id(pid) {
            st.paths.presets_dir.as_ref().map(|b| b.join("tryon").join(pid))
        } else {
            None
        }
    };

    let garment_bytes = if let Some(b) = pending_garment {
        b
    } else if let Some(dir) = preset_dir_for(&garment_preset_id) {
        if let Some(ref_p) = preset_ref_file(&dir) {
            match std::fs::read(&ref_p) {
                Ok(b) if !b.is_empty() => b,
                _ => {
                    send_event(&out_tx, serde_json::json!({"type": "error", "message": "Failed to read preset garment image."})).await;
                    drop(out_tx);
                    let _ = send_task.await;
                    return;
                }
            }
        } else {
            send_event(&out_tx, serde_json::json!({"type": "error", "message": "Preset garment image not found."})).await;
            drop(out_tx);
            let _ = send_task.await;
            return;
        }
    } else {
        send_event(&out_tx, serde_json::json!({"type": "error", "message": "Missing garment image for live try-on stream."})).await;
        drop(out_tx);
        let _ = send_task.await;
        return;
    };

    let session_dir = st.paths.work_dir.join("tryon_live_session");
    let _ = std::fs::create_dir_all(&session_dir);
    let ref_path = session_dir.join("garment.png");
    if let Err(e) = std::fs::write(&ref_path, &garment_bytes) {
        send_event(&out_tx, serde_json::json!({"type": "error", "message": format!("Write garment failed: {e}")})).await;
        drop(out_tx);
        let _ = send_task.await;
        return;
    }

    let wearact_bin = match st.paths.wearact_engine_path.clone() {
        Some(p) => p,
        None => {
            send_event(&out_tx, serde_json::json!({"type": "error", "message": "WearAct binary not configured."})).await;
            drop(out_tx);
            let _ = send_task.await;
            return;
        }
    };
    let wearact_bin = clean_win_path(&wearact_bin);
    let root = clean_win_path(&st.paths.wearact_model_root);
    let dit_p = root.join("wearact-480p-fp8-e4m3.safetensors");
    let enc_p = root.join("wan22_vae_encoder_bf16.safetensors");
    let dec_p = root.join("lightvae_wan22_64ch_decoder.safetensors");
    let ref_path = clean_win_path(&ref_path);
    let cond_p = clean_win_path(
        &preset_dir_for(&garment_preset_id)
            .map(|d| d.join("cond.safetensors"))
            .filter(|p| p.is_file())
            .or_else(|| {
                st.paths
                    .presets_dir
                    .as_ref()
                    .map(|b| b.join("tryon").join("01_higgsfield_black_tee").join("cond.safetensors"))
                    .filter(|p| p.is_file())
            })
            .or_else(|| {
                st.paths
                    .presets_dir
                    .as_ref()
                    .map(|b| b.join("tryon").join("dance_01").join("cond.safetensors"))
                    .filter(|p| p.is_file())
            })
            .unwrap_or_else(|| root.join("default_cond.safetensors")),
    );

    let mut std_cmd = std::process::Command::new(&wearact_bin);
    if let Some(dir) = wearact_bin.parent() {
        let clean_dir = clean_win_path(dir);
        std_cmd.current_dir(&clean_dir);
        let current_path = std::env::var_os("PATH").unwrap_or_default();
        let mut paths = vec![clean_dir];
        paths.extend(std::env::split_paths(&current_path));
        if let Ok(joined) = std::env::join_paths(paths) {
            std_cmd.env("PATH", joined);
        }
    }
    std_cmd
        .arg("--live-worker")
        .arg("--dit")
        .arg(&dit_p)
        .arg("--vae-enc")
        .arg(&enc_p)
        .arg("--vae-dec")
        .arg(&dec_p)
        .arg("--cond")
        .arg(&cond_p)
        .arg("--ref-image")
        .arg(&ref_path)
        .arg("--width")
        .arg(width.to_string())
        .arg("--height")
        .arg(height.to_string())
        .env("FFMPEG_PATH", resolve_ffmpeg_exe_for(&st))
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        std_cmd.creation_flags(0x08000000);
    }

    st.log(format!(
        "[tryon-live] Spawning persistent {} --live-worker ({width}x{height})",
        wearact_bin.display()
    ))
    .await;
    let mut child = match std_cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            send_event(&out_tx, serde_json::json!({"type": "error", "message": format!("Spawn wearact_native failed: {e}")})).await;
            drop(out_tx);
            let _ = send_task.await;
            return;
        }
    };

    let child_stdin = child.stdin.take().unwrap();
    let child_stdout = child.stdout.take().unwrap();
    let mut child_stderr = child.stderr.take().unwrap();
    let (cmd_tx, mut cmd_rx) = mpsc::channel::<WearActLiveCmd>(4);
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<Result<serde_json::Value, String>>();
    let (resp_tx, mut resp_rx) = mpsc::channel::<WearActLiveResp>(4);
    let frame_bytes = (width as usize) * (height as usize) * 3;

    let worker_handle = tokio::task::spawn_blocking(move || {
        use std::io::{BufRead, BufReader, Read, Write};
        let mut reader = BufReader::new(child_stdout);
        let mut writer = child_stdin;

        let mut ready_line = String::new();
        match reader.read_line(&mut ready_line) {
            Ok(0) | Err(_) => {
                let mut err_buf = String::new();
                let _ = child_stderr.read_to_string(&mut err_buf);
                let status = child.wait().ok().and_then(|s| s.code());
                let tail: String = err_buf.chars().rev().take(400).collect::<String>().chars().rev().collect();
                let _ = ready_tx.send(Err(format!(
                    "wearact_native --live-worker exited before ready (code={status:?}): {}",
                    tail.trim()
                )));
                return;
            }
            Ok(_) => {
                match serde_json::from_str::<serde_json::Value>(ready_line.trim()) {
                    Ok(v) => {
                        let _ = ready_tx.send(Ok(v));
                    }
                    Err(e) => {
                        let _ = child.kill();
                        let _ = child.wait();
                        let _ = ready_tx.send(Err(format!("Invalid live-worker ready JSON: {e} ({})", ready_line.trim())));
                        return;
                    }
                }
            }
        }

        while let Some(cmd) = cmd_rx.blocking_recv() {
            match cmd {
                WearActLiveCmd::Quit => {
                    let mut hdr = [0u8; 12];
                    hdr[0..4].copy_from_slice(&WEARACT_LIVE_MAGIC.to_le_bytes());
                    hdr[4..8].copy_from_slice(&WEARACT_CMD_QUIT.to_le_bytes());
                    let _ = writer.write_all(&hdr);
                    let _ = writer.flush();
                    break;
                }
                WearActLiveCmd::Reset { ref_rgb } => {
                    let param = ref_rgb.as_ref().map(|v| v.len() as u32).unwrap_or(0);
                    let mut hdr = [0u8; 12];
                    hdr[0..4].copy_from_slice(&WEARACT_LIVE_MAGIC.to_le_bytes());
                    hdr[4..8].copy_from_slice(&WEARACT_CMD_RESET.to_le_bytes());
                    hdr[8..12].copy_from_slice(&param.to_le_bytes());
                    if writer.write_all(&hdr).is_err()
                        || ref_rgb.as_ref().is_some_and(|b| writer.write_all(b).is_err())
                        || writer.flush().is_err()
                    {
                        let _ = resp_tx.blocking_send(WearActLiveResp::Error("Failed writing reset to worker".into()));
                        break;
                    }
                    let mut ack = [0u8; 24];
                    if reader.read_exact(&mut ack).is_err() {
                        let _ = resp_tx.blocking_send(WearActLiveResp::Error("Worker closed during reset".into()));
                        break;
                    }
                    let vram_mib = u32::from_le_bytes(ack[20..24].try_into().unwrap());
                    let _ = resp_tx.blocking_send(WearActLiveResp::ResetAck { vram_mib });
                }
                WearActLiveCmd::Chunk { num_frames, rgb } => {
                    let mut hdr = [0u8; 12];
                    hdr[0..4].copy_from_slice(&WEARACT_LIVE_MAGIC.to_le_bytes());
                    hdr[4..8].copy_from_slice(&WEARACT_CMD_CHUNK.to_le_bytes());
                    hdr[8..12].copy_from_slice(&num_frames.to_le_bytes());
                    if writer.write_all(&hdr).is_err() || writer.write_all(&rgb).is_err() || writer.flush().is_err() {
                        let _ = resp_tx.blocking_send(WearActLiveResp::Error("Failed writing frames to worker".into()));
                        break;
                    }
                    let mut rhdr = [0u8; 24];
                    if reader.read_exact(&mut rhdr).is_err() {
                        let _ = resp_tx.blocking_send(WearActLiveResp::Error("Worker closed while rendering chunk".into()));
                        break;
                    }
                    let magic = u32::from_le_bytes(rhdr[0..4].try_into().unwrap());
                    let rcmd = u32::from_le_bytes(rhdr[4..8].try_into().unwrap());
                    let chunk_idx = u32::from_le_bytes(rhdr[8..12].try_into().unwrap());
                    let out_frames = u32::from_le_bytes(rhdr[12..16].try_into().unwrap());
                    let wall_ms_x10 = u32::from_le_bytes(rhdr[16..20].try_into().unwrap());
                    let vram_mib = u32::from_le_bytes(rhdr[20..24].try_into().unwrap());
                    if magic != WEARACT_LIVE_MAGIC || rcmd != WEARACT_CMD_CHUNK {
                        let _ = resp_tx.blocking_send(WearActLiveResp::Error(format!("Worker returned error cmd={rcmd}")));
                        break;
                    }
                    let out_len = (out_frames as usize) * frame_bytes;
                    let mut out_rgb = vec![0u8; out_len];
                    if reader.read_exact(&mut out_rgb).is_err() {
                        let _ = resp_tx.blocking_send(WearActLiveResp::Error("Truncated RGB chunk from worker".into()));
                        break;
                    }
                    if resp_tx
                        .blocking_send(WearActLiveResp::Chunk {
                            chunk_idx,
                            num_frames: out_frames,
                            wall_ms_x10,
                            vram_mib,
                            rgb: out_rgb,
                        })
                        .is_err()
                    {
                        break;
                    }
                }
            }
        }
        let _ = child.kill();
        let _ = child.wait();
    });

    match ready_rx.await {
        Ok(Ok(ready_json)) => {
            send_event(&out_tx, ready_json).await;
        }
        Ok(Err(e)) => {
            send_event(&out_tx, serde_json::json!({"type": "error", "message": e})).await;
            drop(cmd_tx);
            let _ = worker_handle.await;
            drop(out_tx);
            let _ = send_task.await;
            return;
        }
        Err(_) => {
            send_event(&out_tx, serde_json::json!({"type": "error", "message": "Live worker failed to start."})).await;
            drop(cmd_tx);
            let _ = worker_handle.await;
            drop(out_tx);
            let _ = send_task.await;
            return;
        }
    }

    // Forward worker responses -> WS client
    let out_tx_resp = out_tx.clone();
    let resp_task = tokio::spawn(async move {
        while let Some(resp) = resp_rx.recv().await {
            match resp {
                WearActLiveResp::Chunk {
                    chunk_idx: _,
                    num_frames,
                    wall_ms_x10,
                    vram_mib,
                    rgb,
                } => {
                    let mut pkt = Vec::with_capacity(21 + rgb.len());
                    pkt.push(0x02);
                    pkt.extend_from_slice(&width.to_le_bytes());
                    pkt.extend_from_slice(&height.to_le_bytes());
                    pkt.extend_from_slice(&num_frames.to_le_bytes());
                    pkt.extend_from_slice(&wall_ms_x10.to_le_bytes());
                    pkt.extend_from_slice(&vram_mib.to_le_bytes());
                    pkt.extend_from_slice(&rgb);
                    if out_tx_resp.send(Message::Binary(pkt)).await.is_err() {
                        break;
                    }
                }
                WearActLiveResp::ResetAck { vram_mib } => {
                    send_event(&out_tx_resp, serde_json::json!({"type": "reset_ok", "vram_mib": vram_mib})).await;
                }
                WearActLiveResp::Error(msg) => {
                    send_event(&out_tx_resp, serde_json::json!({"type": "error", "message": msg})).await;
                    break;
                }
            }
        }
    });

    // Phase 2: stream RGB24 chunks & live garment hot-swaps
    while let Some(Ok(msg)) = ws_rx.next().await {
        match msg {
            Message::Binary(b) if b.len() >= 13 && b[0] == 0x02 => {
                let num_frames = u32::from_le_bytes(b[1..5].try_into().unwrap());
                let req_w = u32::from_le_bytes(b[5..9].try_into().unwrap());
                let req_h = u32::from_le_bytes(b[9..13].try_into().unwrap());
                let expected = (num_frames as usize) * frame_bytes;
                if req_w != width || req_h != height || b.len() != 13 + expected {
                    send_event(&out_tx, serde_json::json!({"type": "error", "message": "Invalid RGB chunk dimensions or length."})).await;
                    break;
                }
                if cmd_tx
                    .send(WearActLiveCmd::Chunk {
                        num_frames,
                        rgb: b[13..].to_vec(),
                    })
                    .await
                    .is_err()
                {
                    break;
                }
            }
            Message::Binary(b) if b.len() > 1 && b[0] == 0x03 => {
                match letterbox_image_to_rgb24(&b[1..], width, height) {
                    Ok(rgb) => {
                        if cmd_tx.send(WearActLiveCmd::Reset { ref_rgb: Some(rgb) }).await.is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        send_event(&out_tx, serde_json::json!({"type": "error", "message": e})).await;
                    }
                }
            }
            Message::Text(txt) => {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                    match v.get("type").and_then(|t| t.as_str()) {
                        Some("stop") => break,
                        Some("reset") => {
                            if cmd_tx.send(WearActLiveCmd::Reset { ref_rgb: None }).await.is_err() {
                                break;
                            }
                        }
                        Some("set_garment") => {
                            if let Some(pid) = v.get("garment_preset_id").and_then(|s| s.as_str()) {
                                if let Some(dir) = preset_dir_for(pid) {
                                    if let Some(ref_p) = preset_ref_file(&dir) {
                                        if let Ok(bytes) = std::fs::read(&ref_p) {
                                            if let Ok(rgb) = letterbox_image_to_rgb24(&bytes, width, height) {
                                                let _ = cmd_tx.send(WearActLiveCmd::Reset { ref_rgb: Some(rgb) }).await;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            Message::Close(_) => break,
            _ => {}
        }
    }

    let _ = cmd_tx.send(WearActLiveCmd::Quit).await;
    drop(cmd_tx);
    let _ = worker_handle.await;
    let _ = resp_task.await;
    drop(out_tx);
    let _ = send_task.await;
}

async fn handle_swap_status(State(st): State<Arc<NativeEngineState>>) -> Response {
    let available = st.loxi_ready();
    let vsr_available = st.video_edit_vsr_available();
    let last_metrics = st.swap_last_metrics.read().await.clone();
    let is_amd = st
        .paths
        .loxi_engine_path
        .as_ref()
        .is_some_and(|p| {
            let s = p.to_string_lossy().to_ascii_lowercase();
            s.contains("win-amd") || s.contains("windows-amd")
        });
    let engine_name = if cfg!(target_os = "macos") {
        "Loxi-Edit (Swift MLX Q8 + Wan2.1 LightVAE)"
    } else if is_amd {
        "Loxi-Edit (FP8 + AMD HIP WMMA)"
    } else {
        "Loxi-Edit (FP8 + NVIDIA CUDA)"
    };
    Json(serde_json::json!({
        "available": available,
        "busy": st.swap_busy.load(Ordering::Relaxed),
        "engine_name": engine_name,
        "models": [
            {
                "id": "loxi-edit-fp8",
                "name": if cfg!(target_os = "macos") {
                    "Loxi-Edit (Swift MLX Q8 + Wan2.1 LightVAE)"
                } else {
                    "Loxi-Edit (FP8 + Wan2.1 LightVAE)"
                },
                "available": available
            }
        ],
        "resolutions": ["480p_rt", "480p_light", "384x672", "480x832", "320x576"],
        "default_resolution": "480p_rt",
        "vsr_available": vsr_available,
        "repo_url": "https://github.com/locraftapp/locavatar",
        "upstream_url": "https://github.com/Soul-AILab/Loxi-Edit",
        "presets": list_swap_presets(&st),
        "last_metrics": last_metrics
    }))
    .into_response()
}

async fn handle_swap_run(
    State(st): State<Arc<NativeEngineState>>,
    req: Request,
) -> Response {
    if !st.loxi_ready() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            "Loxi-Edit native engine or model weights are not installed. Download Loxi-Edit in Settings → Models.",
        )
            .into_response();
    }

    let mut mp = match Multipart::from_request(req, &st).await {
        Ok(mp) => mp,
        Err(e) => return (StatusCode::BAD_REQUEST, format!("Invalid multipart body: {e}")).into_response(),
    };

    let mut fields: HashMap<String, String> = HashMap::new();
    let mut video_bytes: Option<Vec<u8>> = None;
    let mut ref_bytes: Option<Vec<u8>> = None;
    while let Ok(Some(field)) = mp.next_field().await {
        let name = field.name().unwrap_or_default().to_string();
        if name == "video" {
            if let Ok(b) = field.bytes().await {
                if !b.is_empty() {
                    video_bytes = Some(b.to_vec());
                }
            }
        } else if name == "ref" {
            if let Ok(b) = field.bytes().await {
                if !b.is_empty() {
                    ref_bytes = Some(b.to_vec());
                }
            }
        } else if let Ok(v) = field.text().await {
            fields.insert(name, v.trim().to_string());
        }
    }

    let preset_id = fields.get("preset_id").map(String::as_str).unwrap_or("").trim();
    let ref_preset_id = fields
        .get("ref_preset_id")
        .map(String::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(preset_id)
        .trim();

    if video_bytes.is_none() && is_valid_preset_id(preset_id) {
        if let Some(base) = st.paths.presets_dir.as_ref() {
            let p = base.join("swap").join(preset_id).join("input.mp4");
            if let Ok(b) = std::fs::read(&p) {
                if !b.is_empty() {
                    video_bytes = Some(b);
                }
            }
        }
    }
    if ref_bytes.is_none() && is_valid_preset_id(ref_preset_id) {
        if let Some(base) = st.paths.presets_dir.as_ref() {
            let dir = base.join("swap").join(ref_preset_id);
            if let Some(ref_p) = preset_ref_file(&dir) {
                if let Ok(b) = std::fs::read(&ref_p) {
                    if !b.is_empty() {
                        ref_bytes = Some(b);
                    }
                }
            }
        }
    }

    let Some(video_bytes) = video_bytes else {
        return (StatusCode::BAD_REQUEST, "Missing driving video upload ('video')").into_response();
    };
    let Some(ref_bytes) = ref_bytes else {
        return (StatusCode::BAD_REQUEST, "Missing reference character upload ('ref')").into_response();
    };

    let resolution = fields.get("resolution").map(String::as_str).unwrap_or("480p_rt");
    let (infer_w, infer_h, out_w, out_h, cas, use_light_dec): (u32, u32, u32, u32, f32, bool) = match resolution {
        "480p_light" => (480, 832, 480, 832, 0.0, true),
        "384x672" => (384, 672, 384, 672, 0.0, true),
        "480x832" => (480, 832, 480, 832, 0.0, false),
        "320x576" => (320, 576, 320, 576, 0.0, true),
        _ => (384, 672, 480, 832, 0.38, true), // 480p_rt
    };
    let max_frames: u32 = fields
        .get("max_frames")
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(61)
        .clamp(9, 330);
    let vsr_scale = parse_vsr_scale(&fields);

    let Ok(_lease) = st.video_lease.try_lock() else {
        return (StatusCode::CONFLICT, "Another GPU job or avatar call is currently active").into_response();
    };

    let job_id = new_video_edit_job_id(&st);
    let job_dir = st.paths.work_dir.join("swap_jobs").join(&job_id);
    if let Err(e) = std::fs::create_dir_all(&job_dir) {
        return (StatusCode::INTERNAL_SERVER_ERROR, format!("Create swap job dir failed: {e}")).into_response();
    }
    let in_video = job_dir.join("input.mp4");
    let in_ref = job_dir.join("ref.png");
    let out_mp4 = job_dir.join("output.mp4");
    if let Err(e) = std::fs::write(&in_video, &video_bytes) {
        return (StatusCode::INTERNAL_SERVER_ERROR, format!("Write input video failed: {e}")).into_response();
    }
    if let Err(e) = std::fs::write(&in_ref, &ref_bytes) {
        return (StatusCode::INTERNAL_SERVER_ERROR, format!("Write reference image failed: {e}")).into_response();
    }

    // Release any resident Live Avatar GPU worker so the 29 GiB APU stays safely under budget.
    if st.worker.lock().await.take().is_some() {
        st.log("[swap] Unloaded live avatar worker to free GPU memory for Loxi-Edit.").await;
    }

    st.swap_busy.store(true, Ordering::Relaxed);
    let loxi_bin = st.paths.loxi_engine_path.clone().expect("loxi_ready checked");
    let root = &st.paths.loxi_model_root;
    let high_p = [
        "loxi_high_mlx_int8_g64.safetensors",
        "loxi_high_mlx_int4_g64.safetensors",
        "loxi_high_fp8_e4m3.safetensors",
    ]
    .iter()
    .map(|f| root.join(f))
    .find(|p| p.is_file())
    .unwrap_or_else(|| root.join("loxi_high_fp8_e4m3.safetensors"));
    let low_p = [
        "loxi_low_mlx_int8_g64.safetensors",
        "loxi_low_mlx_int4_g64.safetensors",
        "loxi_low_fp8_e4m3.safetensors",
    ]
    .iter()
    .map(|f| root.join(f))
    .find(|p| p.is_file())
    .unwrap_or_else(|| root.join("loxi_low_fp8_e4m3.safetensors"));
    let full_vae = root.join("wan21_vae_bf16.safetensors");
    let light_vae = root.join("lightvaew2_1_bf16.safetensors");
    let enc_p = if light_vae.is_file() { light_vae.clone() } else { full_vae.clone() };
    let dec_p = if use_light_dec && light_vae.is_file() {
        light_vae
    } else if full_vae.is_file() {
        full_vae
    } else {
        enc_p.clone()
    };

    let mut cmd = tokio::process::Command::new(&loxi_bin);
    if loxi_bin.file_name().and_then(|s| s.to_str()).is_some_and(|n| n == "locavatar-mlx") {
        cmd.arg("loxi_native");
    }
    if let Some(engine_dir) = loxi_bin.parent() {
        let mut paths = vec![engine_dir.to_path_buf()];
        #[cfg(target_os = "macos")]
        {
            paths.push(Path::new("/opt/homebrew/bin").to_path_buf());
            paths.push(Path::new("/usr/local/bin").to_path_buf());
        }
        if let Some(existing) = std::env::var_os("PATH") {
            paths.extend(std::env::split_paths(&existing));
        }
        if let Ok(joined) = std::env::join_paths(paths) {
            cmd.env("PATH", joined);
        }
    }
    cmd.arg("--high")
        .arg(&high_p)
        .arg("--low")
        .arg(&low_p)
        .arg("--vae-enc")
        .arg(&enc_p)
        .arg("--vae-dec")
        .arg(&dec_p)
        .arg("--input-video")
        .arg(&in_video)
        .arg("--ref-image")
        .arg(&in_ref)
        .arg("--width")
        .arg(infer_w.to_string())
        .arg("--height")
        .arg(infer_h.to_string())
        .arg("--out-width")
        .arg(out_w.to_string())
        .arg("--out-height")
        .arg(out_h.to_string())
        .arg("--cas")
        .arg(format!("{cas:.2}"))
        .arg("--max-frames")
        .arg(max_frames.to_string())
        .arg("--out-mp4")
        .arg(&out_mp4);
    cmd.env("FFMPEG_PATH", resolve_ffmpeg_exe_for(&st));
    #[cfg(target_os = "windows")]
    cmd.creation_flags(0x08000000);

    st.log(format!("[swap] Running loxi_native ({infer_w}x{infer_h} -> {out_w}x{out_h}, max_frames={max_frames}, vsr={vsr_scale}x)")).await;
    let output = cmd.output().await;
    let output = match output {
        Ok(o) => o,
        Err(e) => {
            st.swap_busy.store(false, Ordering::Relaxed);
            return (StatusCode::INTERNAL_SERVER_ERROR, format!("Failed to spawn loxi_native: {e}")).into_response();
        }
    };
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    if !output.status.success() || !out_mp4.is_file() {
        st.swap_busy.store(false, Ordering::Relaxed);
        let tail = stderr.chars().rev().take(600).collect::<String>().chars().rev().collect::<String>();
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("loxi_native failed ({:?}): {tail}", output.status.code()),
        )
            .into_response();
    }

    let mut metrics = parse_summary_json(&stdout, "=== LOXI-EDIT NATIVE C++/HIP SUMMARY ===");
    if metrics.as_object().is_none_or(|m| m.is_empty()) {
        metrics = parse_summary_json(&stdout, "=== LOXI-EDIT NATIVE C++/CUDA SUMMARY ===");
    }
    let frames = metrics.get("frames").and_then(|v| v.as_u64()).unwrap_or(max_frames as u64) as u32;
    let mut final_w = out_w;
    let mut final_h = out_h;

    if vsr_scale > 1 && st.video_edit_vsr_available() {
        match apply_nanovsr_to_mp4(&st, &out_mp4, &job_dir, out_w, out_h, frames, 16.0, vsr_scale).await {
            Ok((uw, uh)) => {
                final_w = uw;
                final_h = uh;
            }
            Err(e) => {
                st.log(format!("[swap] NanoVSR {vsr_scale}x skipped: {e}")).await;
            }
        }
    }

    if let Some(obj) = metrics.as_object_mut() {
        obj.insert("width".into(), serde_json::json!(final_w));
        obj.insert("height".into(), serde_json::json!(final_h));
    }
    *st.swap_last_metrics.write().await = Some(metrics.clone());
    st.swap_busy.store(false, Ordering::Relaxed);

    Json(serde_json::json!({
        "job_id": job_id,
        "cached": false,
        "resolution": resolution,
        "input_url": format!("/api/swap/job/{job_id}/input.mp4"),
        "ref_url": format!("/api/swap/job/{job_id}/ref.png"),
        "output_url": format!("/api/swap/job/{job_id}/output.mp4"),
        "metrics": metrics
    }))
    .into_response()
}

fn pack_av_frame(width: u32, height: u32, rgb: &[u8], pcm: &[u8]) -> Vec<u8> {
    let mut pkt = Vec::with_capacity(17 + rgb.len() + pcm.len());
    pkt.push(0x01);
    pkt.extend_from_slice(&width.to_le_bytes());
    pkt.extend_from_slice(&height.to_le_bytes());
    pkt.extend_from_slice(&(rgb.len() as u32).to_le_bytes());
    pkt.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
    pkt.extend_from_slice(rgb);
    pkt.extend_from_slice(pcm);
    pkt
}

#[derive(Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum InputMode {
    Text,
    Voice,
}

#[derive(Deserialize)]
struct WsControlMsg {
    #[serde(rename = "type")]
    msg_type: String,
    language: Option<String>,
    llm: Option<DialogueConfig>,
    mode: Option<InputMode>,
    /// Optional, exact MOSS voice ID requested by this connection.
    /// Older callers still use the global voice selection.
    voice: Option<String>,
    /// Payload for `{"type":"text"}` turns.
    text: Option<String>,
}

/// Synthetic RGB frame used when the native video engine is unavailable.
/// It keeps the transport and the canvas rendering path identical to a real
/// frame, so the UI can be exercised end-to-end without vidu_generate.
/// Source image for the synthetic stream. It is rendered slightly larger than
/// the output so every frame can be cropped from a slowly drifting window,
/// which reads as camera/head movement instead of a frozen photo.
struct MockSource {
    width: usize,
    height: usize,
    rgb: Vec<u8>,
}

const MOCK_OVERSCAN: f32 = 1.08;

fn mock_source(width: u32, height: u32, portrait: Option<&[u8]>) -> MockSource {
    let sw = ((width as f32) * MOCK_OVERSCAN).ceil() as u32;
    let sh = ((height as f32) * MOCK_OVERSCAN).ceil() as u32;
    if let Some(bytes) = portrait {
        if let Ok(img) = image::load_from_memory(bytes) {
            let fitted = img.resize_to_fill(sw, sh, image::imageops::FilterType::Triangle);
            let rgb = fitted.to_rgb8();
            if rgb.len() == (sw as usize) * (sh as usize) * 3 {
                return MockSource {
                    width: sw as usize,
                    height: sh as usize,
                    rgb: rgb.into_raw(),
                };
            }
        }
    }
    let mut rgb = vec![0u8; (sw as usize) * (sh as usize) * 3];
    for y in 0..sh as usize {
        for x in 0..sw as usize {
            let i = (y * sw as usize + x) * 3;
            let fx = x as f32 / sw as f32;
            let fy = y as f32 / sh as f32;
            rgb[i] = (60.0 + fx * 120.0) as u8;
            rgb[i + 1] = (70.0 + (1.0 - fy) * 90.0) as u8;
            rgb[i + 2] = (170.0 + fx * 60.0) as u8;
        }
    }
    MockSource {
        width: sw as usize,
        height: sh as usize,
        rgb,
    }
}

/// Crop a drifting window out of the source and add a soft travelling highlight.
fn mock_frame(src: &MockSource, width: u32, height: u32, tick: usize) -> Vec<u8> {
    let (w, h) = (width as usize, height as usize);
    let span_x = src.width.saturating_sub(w) as f32;
    let span_y = src.height.saturating_sub(h) as f32;
    let phase = tick as f32 * 0.035;
    let ox = (span_x * 0.5 + (phase.sin() * span_x * 0.45)).clamp(0.0, span_x) as usize;
    let oy = (span_y * 0.5 + (phase.cos() * span_y * 0.45)).clamp(0.0, span_y) as usize;

    let mut out = vec![0u8; w * h * 3];
    for y in 0..h {
        let sy = (oy + y).min(src.height - 1);
        let src_row = sy * src.width * 3 + ox * 3;
        let dst_row = y * w * 3;
        let len = w * 3;
        out[dst_row..dst_row + len]
            .copy_from_slice(&src.rgb[src_row..src_row + len]);
    }

    // Soft band so motion stays visible even when the drift is near its extremes.
    let band = (tick as f32 * 0.06).sin() * 0.5 + 0.5;
    let center = band * h as f32;
    let mut y = 0usize;
    while y < h {
        let d = (y as f32 - center).abs();
        if d < 160.0 {
            let gain = 1.0 + 0.06 * (1.0 - d / 160.0);
            let row = y * w * 3;
            for px in 0..w {
                let i = row + px * 3;
                for c in 0..3 {
                    out[i + c] = ((out[i + c] as f32) * gain).min(255.0) as u8;
                }
            }
        }
        y += 2;
    }
    out
}

async fn handle_native_ws(
    ws: WebSocketUpgrade,
    State(st): State<Arc<NativeEngineState>>,
) -> Response {
    // Reserve before the HTTP 101, not after the socket task is scheduled.
    // Dropping the callback on a failed upgrade also releases the lease.
    let Ok(lease) = st.video_lease.clone().try_lock_owned() else {
        return (StatusCode::CONFLICT, "A call or portrait update is already active").into_response();
    };
    if st.phase.read().await.as_str() != "ready" {
        return (StatusCode::CONFLICT, "Wait for the desktop to be ready").into_response();
    }
    ws.on_upgrade(move |socket| async move {
        let _lease = lease;
        // If a Try-On or Swap job temporarily unloaded the avatar worker to fit in 29 GiB,
        // transparently respawn it before starting the live dialogue session.
        let need_respawn = st.worker.lock().await.is_none();
        if need_respawn {
            let active_engine = st.video_engine.read().await.clone();
            if st.engine_binary_ready(&active_engine) {
                let portrait_png = st.portrait_png.read().await.clone();
                let dims = *st.avatar_dims.read().await;
                let size = st.size.read().await.clone();
                let scale = parse_size_preset(&size).map(|(_, s)| s).unwrap_or(1);
                if let Ok(w) = st.spawn_video_for(&active_engine, portrait_png, dims, scale).await {
                    *st.worker.lock().await = Some(w);
                    st.log(format!("[ws] Respawned {active_engine} live worker on demand.")).await;
                }
            }
        }
        run_ws_session(socket, st).await;
    })
}

async fn send_event(tx: &mpsc::Sender<Message>, json: serde_json::Value) {
    let _ = tx.send(Message::Text(json.to_string())).await;
}

fn render_duration(stereo_samples: usize) -> f64 {
    let seconds = stereo_samples as f64 / (2.0 * TTS_SAMPLE_RATE as f64);
    (((seconds + 0.20) * 2.0).ceil() / 2.0).clamp(1.0, 12.0)
}

fn prepare_driving_audio(pcm: &mut Vec<i16>) -> f64 {
    let duration = render_duration(pcm.len());
    // The native worker requires the file to cover the complete half-second
    // grid. Preserve samples in the window and supply actual zero-valued PCM,
    // rather than asking FFmpeg/the CUDA worker to invent a silent tail.
    pcm.resize((duration * f64::from(TTS_SAMPLE_RATE)) as usize * 2, 0);
    duration
}

/// Both post-ASR text and typed text use this path. Deliver the text independently
/// of audio/video availability and only report a native render after the worker
/// actually sends frames and finishes the request.
async fn reply_turn(
    st: &Arc<NativeEngineState>,
    tx: &mpsc::Sender<Message>,
    playing: &AtomicBool,
    input: &str,
    language: &str,
    dialogue: Option<&DialogueConfig>,
    session_voice: Option<&str>,
) {
    // Snapshot voice identity before any asynchronous response generation.
    // Preview/other clients must not change a turn's voice behind the UI.
    let voice = match session_voice {
        Some(id) => id.to_owned(),
        None => st.current_voice.read().await.clone(),
    };
    playing.store(true, Ordering::Relaxed);
    send_event(tx, serde_json::json!({"type": "transcript", "text": input})).await;
    let llm_start = Instant::now();
    let reply = if let Some(config) = dialogue {
        compose_reply(config, input, language)
            .await
            .ok()
            .filter(|text| !text.trim().is_empty())
            .unwrap_or_else(|| {
                if language == "zh" { "抱歉，暂时无法回复。".into() }
                else { "Sorry, I couldn't reply just now.".into() }
            })
    } else {
        local_dialogue::reply(input, language)
    };
    let llm_ms = llm_start.elapsed().as_millis();
    send_event(tx, serde_json::json!({"type": "reply_text", "text": reply})).await;

    if let Err(error) = render_reply(st.clone(), tx.clone(), reply, voice, llm_ms).await {
        st.log(format!("Reply media unavailable: {error}")).await;
        send_event(tx, serde_json::json!({"type": "turn_error", "message": error})).await;
    }
    playing.store(false, Ordering::Relaxed);
    send_event(tx, serde_json::json!({"type": "idle"})).await;
}

async fn render_reply(
    st: Arc<NativeEngineState>,
    tx: mpsc::Sender<Message>,
    reply: String,
    voice: String,
    llm_ms: u128,
) -> Result<(), String> {
    let media = st.clone();
    let tx_frames = tx.clone();
    let (source, total_frames, render_ms) = tokio::task::spawn_blocking(move || {
        let tts_start = Instant::now();
        let mut pcm = media.tts.blocking_lock().as_mut()
            .ok_or("Voice output is not available; the text reply is still shown.")?
            .synthesize(&reply, &voice)?;
        if pcm.is_empty() || pcm.len() % 2 != 0 {
            return Err("TTS returned no usable stereo audio.".to_string());
        }
        let tts_ms = tts_start.elapsed().as_millis();
        let duration = prepare_driving_audio(&mut pcm);
        let start = Instant::now();
        let tx = tx_frames;
        let speak = |first| {
            let _ = tx.blocking_send(Message::Text(serde_json::json!({
                "type": "speaking", "llm_ms": llm_ms, "tts_ms": tts_ms, "vidu_first_ms": first,
                "voice": voice
            }).to_string()));
        };

        let mut workers = media.worker.blocking_lock();
        if let Some(worker) = workers.as_mut() {
            let id = media.next_req_id.fetch_add(1, Ordering::Relaxed);
            let wav = media.paths.work_dir.join(format!("turn-{id}.wav"));
            std::fs::write(&wav, encode_wav_stereo_48k(&pcm)?)
                .map_err(|e| format!("Could not write reply audio: {e}"))?;
            let width = worker.width;
            let height = worker.height;
            let frame_rgb = width as usize * height as usize * 3;
            let frame_pcm = TTS_SAMPLE_RATE as usize * 4 / FPS as usize;
            let mut frames = 0;
            let mut disconnected = false;
            let result = worker.render_stream(id, duration, false, 42, Some(&wav.to_string_lossy()), |chunk| {
                if chunk.count == 0 || chunk.rgb.len() != chunk.count * frame_rgb ||
                    chunk.pcm.len() != chunk.count * frame_pcm {
                    return Err("Native video returned an invalid media payload.".to_string());
                }
                if frames == 0 {
                    speak(Some(start.elapsed().as_millis()));
                }
                for (rgb, pcm) in chunk.rgb.chunks_exact(frame_rgb).zip(chunk.pcm.chunks_exact(frame_pcm)) {
                    if !disconnected {
                        disconnected = tx.blocking_send(Message::Binary(pack_av_frame(width, height, rgb, pcm))).is_err();
                    }
                    frames += 1;
                }
                // Drain the worker even if this client disconnected so a later
                // session never reads half of an earlier binary response.
                Ok(())
            });
            let _ = std::fs::remove_file(wav);
            match result {
                Ok(false) if frames == (duration * FPS as f64) as usize => {
                    return Ok(("native", frames, start.elapsed().as_millis()));
                }
                Ok(_) => return Err("Native video did not finish rendering the reply.".to_string()),
                Err(error) => {
                    // A failed worker may have left partial bytes in its pipe.
                    workers.take();
                    return Err(error);
                }
            }
        }

        // Only an explicitly unavailable worker uses the poster/audio path.
        drop(workers);
        let (width, height) = *media.output_dims.blocking_read();
        let poster = std::fs::read(media.portrait_png.blocking_read().clone()).ok();
        let base = mock_source(width, height, poster.as_deref());
        let rgb = mock_frame(&base, width, height, 0);
        let frame_samples = TTS_SAMPLE_RATE as usize * 2 / FPS as usize;
        let frames = (duration * FPS as f64) as usize;
        let mut sent = 0;
        speak(None);
        for frame in 0..frames {
            let start = frame * frame_samples;
            let mut audio = vec![0u8; frame_samples * 2];
            for (dst, sample) in audio.chunks_exact_mut(2).zip(pcm.iter().skip(start).take(frame_samples)) {
                dst.copy_from_slice(&sample.to_le_bytes());
            }
            if tx.blocking_send(Message::Binary(pack_av_frame(width, height, &rgb, &audio))).is_err() {
                break;
            }
            sent += 1;
        }
        Ok(("poster", sent, start.elapsed().as_millis()))
    }).await.map_err(|e| e.to_string())??;

    send_event(&tx, serde_json::json!({
        "type": "rendered", "source": source, "total_frames": total_frames, "render_ms": render_ms,
    })).await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duration_uses_stereo_frames_and_native_half_second_windows() {
        let sr = TTS_SAMPLE_RATE as usize * 2;
        assert_eq!(render_duration(sr / 4), 1.0);
        assert_eq!(render_duration(sr), 1.5);
        assert_eq!(render_duration(sr + sr / 3), 2.0);
        assert_eq!(render_duration(sr * 15), 12.0);
    }

    #[test]
    fn pads_pcm_to_the_entire_worker_window() {
        let sr = TTS_SAMPLE_RATE as usize * 2;
        let mut pcm = vec![123; sr + 2];
        assert_eq!(prepare_driving_audio(&mut pcm), 1.5);
        assert_eq!(pcm.len(), sr * 3 / 2);
        assert!(pcm[..sr + 2].iter().all(|&sample| sample == 123));
        assert!(pcm[sr + 2..].iter().all(|&sample| sample == 0));
    }

    // Manual integration fixture. Uses the same TTS, ASR, CUDA worker and
    // loopback WS routes as desktop; no seeded reply, mock server or microphone.
    // Run with --ignored --nocapture and use a dedicated local test directory.
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "requires local TTS, CUDA engine and model weights"]
    async fn serve_real_desktop_backend() {
        let path = |key| PathBuf::from(std::env::var_os(key).expect(key));
        let model_root = path("LOCAVATAR_SMOKE_MODELS");
        let paths = EnginePaths {
            engine_path: path("LOCAVATAR_SMOKE_ENGINE"),
            h3_engine_path: None,
            h3_worker_script: None,
            h3_model_root: model_root.join("h3"),
            wearact_engine_path: None,
            wearact_model_root: model_root.join("wearact-480p-fp8"),
            loxi_engine_path: None,
            loxi_model_root: model_root.join("Loxi-Edit-FP8"),
            nanovsr_engine_path: None,
            presets_dir: None,
            model_root,
            image_path: path("LOCAVATAR_SMOKE_PORTRAIT"),
            work_dir: path("LOCAVATAR_SMOKE_WORK"),
            initial_video_engine: "vidu-s3".to_string(),
        };
        let port = std::env::var("LOCAVATAR_SMOKE_PORT").unwrap().parse().unwrap();
        let state = NativeEngineState::new(paths);
        state.initialize().await.unwrap();
        assert!(state.worker.lock().await.is_some(), "native CUDA required");
        assert!(state.tts.lock().await.is_some(), "real MOSS TTS required");
        println!("accepted desktop models; websocket port {port}");
        start_http_server(state, port).await.unwrap();
    }

    #[test]
    fn mode_is_optional_and_can_select_text_without_audio() {
        let legacy: WsControlMsg = serde_json::from_str(r#"{"type":"start"}"#).unwrap();
        let text: WsControlMsg = serde_json::from_str(r#"{"type":"start","mode":"text"}"#).unwrap();
        assert!(legacy.mode.is_none());
        assert!(legacy.voice.is_none());
        assert!(text.mode == Some(InputMode::Text));
        let both: WsControlMsg = serde_json::from_str(
            r#"{"type":"start","mode":"voice","voice":"Yuewen","llm":null}"#).unwrap();
        assert!(both.mode == Some(InputMode::Voice));
        assert_eq!(both.voice.as_deref(), Some("Yuewen"));
    }
}

async fn run_ws_session(socket: WebSocket, st: Arc<NativeEngineState>) {
    let (mut ws_tx, mut ws_rx) = socket.split();
    let (out_tx, mut out_rx) = mpsc::channel::<Message>(64);

    let send_task = tokio::spawn(async move {
        while let Some(msg) = out_rx.recv().await {
            if ws_tx.send(msg).await.is_err() {
                break;
            }
        }
    });

    let mut vad = None;
    // No VAD, ASR, or microphone input before the client selects voice.
    let mut mode: Option<InputMode> = None;
    let mut language = "zh".to_string();
    let mut llm_cfg: Option<DialogueConfig> = None;
    let mut session_voice: Option<String> = None;

    let mut vad_buf: Vec<i16> = Vec::new();
    let mut speech_buf: Vec<i16> = Vec::new();
    let mut in_speech = false;
    let mut silence_samples = 0usize;
    let mut last_partial = Instant::now();

    // Idle playback task
    let stop_flag = Arc::new(AtomicBool::new(false));
    let playing_reply = Arc::new(AtomicBool::new(false));

    let st_idle = st.clone();
    let tx_idle = out_tx.clone();
    let stop_idle = stop_flag.clone();
    let reply_flag = playing_reply.clone();

    let portrait_bytes = {
        let path = st_idle.portrait_png.read().await.clone();
        std::fs::read(path).ok()
    };

    let idle_task = tokio::spawn(async move {
        let mut idx = 0usize;
        let mut cached: Option<(u32, u32, MockSource)> = None;
        let mut interval = crate::idle_pacing::idle_clock(std::time::Duration::from_micros(1_000_000 / FPS));
        while !stop_idle.load(Ordering::Relaxed) {
            interval.tick().await;
            if reply_flag.load(Ordering::Relaxed) {
                continue;
            }
            let Some(slot) = crate::idle_pacing::try_idle_slot(&tx_idle) else {
                if tx_idle.is_closed() {
                    break;
                }
                continue;
            };
            let guard = st_idle.idle_loop.read().await;
            if let Some(clip) = guard.as_ref().filter(|clip| !clip.frames_rgb.is_empty()) {
                let f = idx % clip.frames_rgb.len();
                let pkt = pack_av_frame(
                    clip.width,
                    clip.height,
                    &clip.frames_rgb[f],
                    &clip.frames_pcm[f],
                );
                if !reply_flag.load(Ordering::Relaxed) {
                    slot.send(Message::Binary(pkt));
                    idx += 1;
                }
                continue;
            }
            drop(guard);
            // No engine: synthesise frames so the canvas path still runs.
            let (mw, mh) = *st_idle.output_dims.read().await;
            if mw > 0 && mh > 0 {
                let needs_build = cached
                    .as_ref()
                    .map(|(w, h, _)| *w != mw || *h != mh)
                    .unwrap_or(true);
                if needs_build {
                    cached = Some((mw, mh, mock_source(mw, mh, portrait_bytes.as_deref())));
                }
                let src = &cached.as_ref().expect("mock source").2;
                let rgb = mock_frame(src, mw, mh, idx);
                let pcm = vec![0u8; 8000];
                let pkt = pack_av_frame(mw, mh, &rgb, &pcm);
                if !reply_flag.load(Ordering::Relaxed) {
                    slot.send(Message::Binary(pkt));
                    idx += 1;
                }
            }
        }
    });

    while let Some(Ok(msg)) = ws_rx.next().await {
        match msg {
            Message::Text(txt) => {
                if let Ok(ctrl) = serde_json::from_str::<WsControlMsg>(&txt) {
                    if ctrl.msg_type == "start" {
                        if let Some(l) = ctrl.language {
                            language = l;
                        }
                        llm_cfg = ctrl.llm;
                        session_voice = ctrl.voice.filter(|id| !id.trim().is_empty());
                        vad_buf.clear();
                        speech_buf.clear();
                        in_speech = false;
                        silence_samples = 0;
                        last_partial = Instant::now();
                        vad = None;
                        let mut voice_unavailable = None;
                        let mut requested = ctrl.mode.unwrap_or(InputMode::Voice);
                        if requested == InputMode::Voice {
                            if let Err(error) = st.ensure_voice_asr().await {
                                st.log(format!("Voice recognition unavailable: {error}")).await;
                                voice_unavailable = Some("Voice recognition is not available. You can still type.");
                                requested = InputMode::Text;
                            } else {
                                let path = st.vad_path.clone();
                                vad = tokio::task::spawn_blocking(move || SileroVad::load(&path).ok())
                                    .await.ok().flatten();
                            }
                        }
                        mode = Some(requested);
                        send_event(&out_tx, serde_json::json!({
                            "type": "ready", "mode": requested,
                            "voice_unavailable": voice_unavailable,
                        })).await;
                    } else if ctrl.msg_type == "voice" && mode.is_some() {
                        // Update this connection, never the global default or a
                        // reply which has already committed to a voice.
                        session_voice = ctrl.voice.filter(|id| !id.trim().is_empty());
                    } else if ctrl.msg_type == "text" && mode.is_some() {
                        let input = ctrl.text.as_deref().unwrap_or_default().trim();
                        if input.chars().count() > 2000 {
                            send_event(&out_tx, serde_json::json!({
                                "type": "turn_error", "message": "Please enter at most 2000 characters.",
                            })).await;
                            send_event(&out_tx, serde_json::json!({"type": "idle"})).await;
                        } else if !input.is_empty() {
                            send_event(&out_tx, serde_json::json!({"type": "endpoint"})).await;
                            let voice = ctrl.voice.as_deref().filter(|id| !id.trim().is_empty())
                                .or(session_voice.as_deref());
                            reply_turn(&st, &out_tx, &playing_reply, input, &language, llm_cfg.as_ref(), voice).await;
                        }
                    } else if ctrl.msg_type == "stop" {
                        break;
                    }
                }
            }
            Message::Binary(pcm_bytes) if mode == Some(InputMode::Voice) => {
                vad_buf.extend(pcm_bytes.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])));
                while vad_buf.len() >= VAD_CHUNK {
                    let block: Vec<i16> = vad_buf.drain(..VAD_CHUNK).collect();
                    let is_speech = if let Some(v) = vad.as_mut() {
                        v.process_chunk(&block).unwrap_or(false)
                    } else {
                        let rms = (block.iter().map(|&x| (x as f32).powi(2)).sum::<f32>()
                            / (VAD_CHUNK as f32)).sqrt();
                        rms > 300.0
                    };

                    if is_speech && !in_speech {
                        in_speech = true;
                        speech_buf.clear();
                        send_event(&out_tx, serde_json::json!({"type": "listening"})).await;
                    }
                    if !in_speech {
                        continue;
                    }

                    speech_buf.extend_from_slice(&block);
                    if is_speech {
                        silence_samples = 0;
                    } else {
                        silence_samples += VAD_CHUNK;
                        if last_partial.elapsed().as_millis() > 350 && speech_buf.len() >= 4800 {
                            last_partial = Instant::now();
                            if let Some(asr) = st.asr.lock().await.as_mut() {
                                if let Ok(txt) = asr.transcribe(&speech_buf, &language) {
                                    if !txt.is_empty() {
                                        send_event(&out_tx, serde_json::json!({"type": "partial", "text": txt})).await;
                                    }
                                }
                            }
                        }
                    }

                    if silence_samples >= 6400 || speech_buf.len() >= 16000 * 12 {
                        in_speech = false;
                        let utterance = std::mem::take(&mut speech_buf);
                        send_event(&out_tx, serde_json::json!({"type": "endpoint"})).await;
                        let input = st.asr.lock().await.as_mut()
                            .and_then(|asr| asr.transcribe(&utterance, &language).ok())
                            .unwrap_or_default();
                        if input.trim().is_empty() {
                            send_event(&out_tx, serde_json::json!({"type": "idle"})).await;
                        } else {
                            reply_turn(&st, &out_tx, &playing_reply, input.trim(), &language, llm_cfg.as_ref(),
                                session_voice.as_deref()).await;
                        }
                    }
                }
            }
            Message::Close(_) => break,
            _ => {}
        }
    }

    stop_flag.store(true, Ordering::Relaxed);
    idle_task.abort();
    send_task.abort();
}

#[cfg(test)]
mod portrait_regressions {
    use super::*;

    fn paths(label: &str) -> EnginePaths {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("locavatar-{label}-{nonce}"));
        std::fs::create_dir_all(&dir).unwrap();
        let image = dir.join("input.png");
        std::fs::write(&image, include_bytes!("../resources/portrait.png")).unwrap();
        let model_root = dir.join("models");
        EnginePaths {
            engine_path: dir.join("not-present"),
            h3_engine_path: None,
            h3_worker_script: None,
            h3_model_root: model_root.join("h3"),
            wearact_engine_path: None,
            wearact_model_root: model_root.join("wearact-480p-fp8"),
            loxi_engine_path: None,
            loxi_model_root: model_root.join("Loxi-Edit-FP8"),
            nanovsr_engine_path: None,
            presets_dir: None,
            model_root,
            image_path: image,
            work_dir: dir,
            initial_video_engine: "vidu-s3".to_string(),
        }
    }

    #[tokio::test]
    async fn startup_without_upscale_reports_native_size() {
        let paths = paths("no-upscale");
        let dir = paths.work_dir.clone();
        let st = NativeEngineState::new(paths);
        let status = st.status_snapshot().await;
        let result = (status.size, status.output_width, status.output_height, status.sizes);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!((&*result.0, result.1, result.2), ("288", 288, 512));
        assert!(result.3.iter().all(|x| !x.ends_with("x2")));
    }

    #[tokio::test]
    async fn invalid_portrait_keeps_last_good_state_and_poster() {
        let paths = paths("invalid-portrait");
        let dir = paths.work_dir.clone();
        let st = NativeEngineState::new(paths);
        *st.phase.write().await = "ready".to_string();
        let existing = dir.join("portrait_fitted.png");
        let existing_bytes = include_bytes!("../resources/portrait.png");
        std::fs::write(&existing, existing_bytes).unwrap();
        let old = st.status_snapshot().await;
        let app = Router::new().route("/portrait", post(handle_portrait)).with_state(st.clone());
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        let listener_task = tokio::spawn(async { axum::serve(listener, app).await.unwrap() });
        let body = "--portrait-test\r\nContent-Disposition: form-data; name=\"fit\"\r\n\r\ncrop\r\n--portrait-test\r\nContent-Disposition: form-data; name=\"portrait\"; filename=\"bad.png\"\r\nContent-Type: image/png\r\n\r\ninvalid image\r\n--portrait-test--\r\n";
        let res = reqwest::Client::new()
            .post(format!("http://{addr}/portrait"))
            .header("content-type", "multipart/form-data; boundary=portrait-test")
            .body(body)
            .send()
            .await
            .unwrap();
        let now = st.status_snapshot().await;
        let unchanged = std::fs::read(&existing).unwrap() == existing_bytes;
        let saved_upload = dir.join("uploaded_source.bin").exists();
        listener_task.abort();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
        assert_eq!(now.phase, "ready", "invalid image must leave working engine ready");
        assert_eq!(now.fit, old.fit);
        assert_eq!(now.size, old.size);
        assert!(unchanged);
        assert!(!saved_upload, "never persist rejected bytes");
    }

    #[tokio::test]
    async fn same_size_upload_updates_poster_and_later_fit_keeps_that_image() {
        let paths = paths("apply-portrait");
        let dir = paths.work_dir.clone();
        let st = NativeEngineState::new(paths);
        *st.phase.write().await = "ready".to_string();
        let app = Router::new()
            .route("/portrait", post(handle_portrait))
            .route("/poster", get(handle_poster))
            .with_state(st);
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::new();
        let mut pixels = Vec::new();
        let mut portraits = Vec::new();
        for (upload, fit) in [(Some([220u8, 10, 5]), "pad"), (Some([1, 30, 200]), "pad"), (None, "crop")] {
            let mut body = format!("--portrait-test\r\nContent-Disposition: form-data; name=\"fit\"\r\n\r\n{fit}\r\n").into_bytes();
            if let Some(color) = upload {
                let img = image::RgbImage::from_pixel(64, 96, image::Rgb(color));
                let mut bytes = std::io::Cursor::new(Vec::new());
                img.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
                body.extend_from_slice(b"--portrait-test\r\nContent-Disposition: form-data; name=\"portrait\"; filename=\"valid.png\"\r\nContent-Type: image/png\r\n\r\n");
                body.extend_from_slice(&bytes.into_inner());
                body.extend_from_slice(b"\r\n");
            }
            body.extend_from_slice(b"--portrait-test--\r\n");
            let res = client.post(format!("http://{addr}/portrait"))
                .header("content-type", "multipart/form-data; boundary=portrait-test")
                .body(body).send().await.unwrap();
            assert_eq!(res.status(), StatusCode::OK);
            let png = client.get(format!("http://{addr}/poster")).send().await.unwrap();
            assert_eq!(png.headers()["cache-control"], "no-store");
            let photo = image::load_from_memory(&png.bytes().await.unwrap()).unwrap().to_rgb8();
            pixels.push(photo.get_pixel(photo.width() / 2, photo.height() / 2).0);
            portraits.push(photo.dimensions());
        }
        task.abort();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(portraits[0], portraits[1], "geometry alone cannot signal a new portrait");
        assert_eq!(pixels, [[220, 10, 5], [1, 30, 200], [1, 30, 200]]);
    }

    #[tokio::test]
    async fn installed_upscaler_is_opt_in() {
        let paths = paths("nano-default");
        let dir = paths.work_dir.clone();
        let models = paths.model_root.join("upscale_models");
        std::fs::create_dir_all(&models).unwrap();
        std::fs::write(models.join("nanovsr_644k_x4.safetensors"), b"present").unwrap();
        let state = NativeEngineState::new(paths);
        let status = state.status_snapshot().await;
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(status.size, "288");
        assert_eq!((status.output_width, status.output_height), (288, 512));
    }

    async fn post_image(addr: std::net::SocketAddr, upload: Option<&[u8]>, size: &str, fit: &str) -> reqwest::Response {
        let mut body = format!("--p\r\nContent-Disposition: form-data; name=\"size\"\r\n\r\n{size}\r\n--p\r\nContent-Disposition: form-data; name=\"fit\"\r\n\r\n{fit}\r\n").into_bytes();
        if let Some(bytes) = upload {
            body.extend_from_slice(b"--p\r\nContent-Disposition: form-data; name=\"portrait\"; filename=\"face.png\"\r\nContent-Type: image/png\r\n\r\n");
            body.extend_from_slice(bytes);
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(b"--p--\r\n");
        reqwest::Client::new().post(format!("http://{addr}/portrait"))
            .header("content-type", "multipart/form-data; boundary=p")
            .body(body).send().await.unwrap()
    }

    #[tokio::test]
    async fn same_portrait_and_profile_keep_revision_but_failed_state_and_changes_rebuild() {
        let paths = paths("profile");
        let dir = paths.work_dir.clone();
        let st = NativeEngineState::new(paths);
        *st.phase.write().await = "ready".to_string();
        let app = Router::new().route("/portrait", post(handle_portrait)).with_state(st.clone());
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async { axum::serve(listener, app).await.unwrap() });
        let mut bytes = std::io::Cursor::new(Vec::new());
        image::RgbImage::new(32, 48).write_to(&mut bytes, image::ImageFormat::Png).unwrap();
        let bytes = bytes.into_inner();
        assert_eq!(post_image(addr, Some(&bytes), "288", "pad").await.status(), StatusCode::OK);
        let revision = st.next_req_id.load(Ordering::Relaxed);
        let poster = st.portrait_png.read().await.clone();
        for upload in [None, Some(bytes.as_slice())] {
            let res = post_image(addr, upload, "288", "pad").await;
            assert_eq!(res.status(), StatusCode::OK);
            assert_eq!(st.next_req_id.load(Ordering::Relaxed), revision, "no image fitting or idle requests");
            assert_eq!(*st.portrait_png.read().await, poster);
            assert_eq!(res.json::<serde_json::Value>().await.unwrap()["unchanged"], true);
        }
        *st.phase.write().await = "error".into();
        assert_eq!(post_image(addr, None, "288", "pad").await.status(), StatusCode::OK);
        assert_eq!(st.next_req_id.load(Ordering::Relaxed), revision + 1);
        let path = st.portrait_png.read().await.clone();
        std::fs::remove_file(path).unwrap();
        for (i, (size, fit)) in [("288", "pad"), ("288", "crop"), ("384", "crop")].into_iter().enumerate() {
            assert_eq!(post_image(addr, None, size, fit).await.status(), StatusCode::OK);
            assert_eq!(st.next_req_id.load(Ordering::Relaxed), revision + 2 + i as u64);
        }
        assert_eq!(post_image(addr, None, "384x2", "crop").await.status(), StatusCode::BAD_REQUEST);
        task.abort();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn session_and_portrait_have_one_exclusive_admission_guard() {
        let paths = paths("admission");
        let dir = paths.work_dir.clone();
        let st = NativeEngineState::new(paths);
        let app = Router::new()
            .route("/portrait", post(handle_portrait))
            .route("/ws", get(handle_native_ws))
            .with_state(st.clone());
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::new();
        let ws = || client.get(format!("http://{addr}/ws"))
            .header("Connection", "Upgrade")
            .header("Upgrade", "websocket")
            .header("Sec-WebSocket-Key", "dGhlIHNhbXBsZSBub25jZQ==")
            .header("Sec-WebSocket-Version", "13").send();
        assert_eq!(ws().await.unwrap().status(), StatusCode::CONFLICT, "loading");
        *st.phase.write().await = "ready".into();
        let first = ws().await.unwrap();
        assert_eq!(first.status(), StatusCode::SWITCHING_PROTOCOLS);
        let session = first.upgrade().await.unwrap();
        assert_eq!(ws().await.unwrap().status(), StatusCode::CONFLICT, "second session");
        assert!(st.status_snapshot().await.busy);
        assert_eq!(post_image(addr, None, "288", "pad").await.status(), StatusCode::CONFLICT);
        drop(session);
        tokio::time::timeout(std::time::Duration::from_secs(3), async {
            while st.status_snapshot().await.busy {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        }).await.unwrap();
        assert_eq!(post_image(addr, None, "288", "pad").await.status(), StatusCode::OK);
        task.abort();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    #[ignore = "requires cached MOSS ONNX CPU assets; no video worker or microphone"]
    async fn native_selected_moss_voice_matches_pcm_even_with_different_engine_default() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::time::{timeout, Duration};
        let moss = std::env::var_os("LOCAVATAR_TEST_MOSS_DIR").expect("explicit CPU cache path");
        let paths = paths("native-moss-voice");
        let dir = paths.work_dir.clone();
        let voices = dir.join("isolated-voices");
        let tts = MossTts::load(std::path::Path::new(&moss), &voices).expect("open CPU voice model");
        assert_eq!(tts.default_voice, "Junhao");
        let available = tts.list_voices();
        assert!(available.iter().any(|v| v.id == "Yuewen" && v.gender.as_deref() == Some("female")));
        let st = NativeEngineState::new(paths);
        *st.current_voice.write().await = tts.default_voice.clone();
        *st.tts.lock().await = Some(tts);
        *st.output_dims.write().await = (64, 64);
        *st.phase.write().await = "ready".into();
        let app = Router::new().route("/ws", get(handle_native_ws)).with_state(st.clone());
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async { axum::serve(listener, app).await.unwrap() });
        let response = reqwest::Client::builder().no_proxy().build().unwrap()
            .get(format!("http://{addr}/ws"))
            .header("Connection", "Upgrade")
            .header("Upgrade", "websocket")
            .header("Sec-WebSocket-Key", "dGhlIHNhbXBsZSBub25jZQ==")
            .header("Sec-WebSocket-Version", "13").send().await.unwrap();
        assert_eq!(response.status(), StatusCode::SWITCHING_PROTOCOLS);
        let mut session = response.upgrade().await.unwrap();

        for (mode, requested, expected, change_during_reply) in [
            ("text", Some(Some("Yuewen")), "Yuewen", true),
            ("text", None, "Junhao", false), // change queued during preceding TTS takes effect now
            ("voice", Some(Some("Yuewen")), "Yuewen", false),
            ("text", Some(None), "Junhao", false), // old clients omit the voice
            ("text", Some(Some("missing-test-voice")), "missing-test-voice", false),
        ] {
            async fn text_frame(session: &mut (impl tokio::io::AsyncWrite + Unpin), payload: String) {
                let mask = [0x77, 0x98, 0x25, 0x64];
                assert!(payload.len() < 126);
                let mut bytes = vec![0x81, 0x80 | payload.len() as u8];
                bytes.extend_from_slice(&mask);
                bytes.extend(payload.bytes().enumerate().map(|(i, b)| b ^ mask[i % 4]));
                session.write_all(&bytes).await.unwrap();
            }

            if let Some(requested) = requested {
                let config = serde_json::json!({
                    "type":"start", "mode":mode, "language":"zh", "voice": requested, "llm": null,
                }).to_string();
                text_frame(&mut session, config).await;
            }
            text_frame(&mut session, serde_json::json!({"type":"text","text":"你好"}).to_string()).await;
            let (voice, pcm_samples, error, reply) = timeout(Duration::from_secs(40), async {
                let mut chosen = None;
                let mut error = None;
                let mut reply = None;
                let mut nonzero = 0;
                let mut done = false;
                loop {
                    let kind = session.read_u8().await.unwrap() & 0x0f;
                    let tag = session.read_u8().await.unwrap() & 0x7f;
                    let len = match tag {
                        126 => session.read_u16().await.unwrap() as usize,
                        127 => session.read_u64().await.unwrap() as usize,
                        v => v as usize,
                    };
                    assert!(len <= 64 * 1024);
                    let mut bytes = vec![0; len];
                    session.read_exact(&mut bytes).await.unwrap();
                    match kind {
                        1 => {
                            let event: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                            match event["type"].as_str() {
                                Some("reply_text") => {
                                    reply = event["text"].as_str().map(str::to_owned);
                                    if change_during_reply {
                                        // Delivered while the first turn already owns its voice.
                                        text_frame(&mut session,
                                            serde_json::json!({"type":"voice","voice":"Junhao"}).to_string()
                                        ).await;
                                    }
                                }
                                Some("speaking") => chosen = event["voice"].as_str().map(str::to_owned),
                                Some("turn_error") => error = event["message"].as_str().map(str::to_owned),
                                Some("rendered") => done = true,
                                Some("idle") if done || error.is_some() => break,
                                _ => (),
                            }
                        }
                        2 if chosen.is_some() => {
                            let rgb = u32::from_le_bytes(bytes[9..13].try_into().unwrap()) as usize;
                            let pcm = u32::from_le_bytes(bytes[13..17].try_into().unwrap()) as usize;
                            assert_eq!(bytes.len(), 17 + rgb + pcm);
                            nonzero += bytes[(17 + rgb)..].chunks_exact(2)
                                .filter(|pair| pair[0] != 0 || pair[1] != 0).count();
                        }
                        _ => (),
                    }
                }
                (chosen, nonzero, error, reply)
            }).await.expect("local CPU response");
            assert_eq!(reply.as_deref(), Some(crate::local_dialogue::reply("你好", "zh").as_str()));
            if expected.starts_with("missing") {
                assert!(voice.is_none() && pcm_samples == 0);
                assert!(error.unwrap().contains(expected));
            } else {
                println!("mode={mode}, session requested={requested:?}, synthesized={voice:?}, nonzero PCM={pcm_samples}");
                assert!(pcm_samples > 100, "expected real synthesized samples");
                assert_eq!(voice.as_deref(), Some(expected));
                assert!(error.is_none());
            }
        }
        assert_eq!(*st.current_voice.read().await, "Junhao",
            "session and per-turn selections must not mutate the global voice");
        drop(session);
        server.abort();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn corrupt_upscale_is_rejected_without_disturbing_native_worker() {
        let paths = paths("nano-corrupt");
        let dir = paths.work_dir.clone();
        let models = paths.model_root.join("upscale_models");
        std::fs::create_dir_all(&models).unwrap();
        let file = models.join("nanovsr_644k_x4.safetensors");
        let manifest: crate::models::Manifest = serde_json::from_str(include_str!("../resources/model-manifest.json")).unwrap();
        let size = manifest.component("upscale").unwrap().files[0].size;
        std::fs::File::create(&file).unwrap().set_len(size).unwrap();
        let state = NativeEngineState::new(paths);
        *state.phase.write().await = "ready".to_string();
        let revision = state.next_req_id.load(Ordering::Relaxed);
        let status = state.status_snapshot().await;
        let app = Router::new().route("/portrait", post(handle_portrait)).with_state(state.clone());
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async { axum::serve(listener, app).await.unwrap() });
        let res = post_image(addr, None, "288x2", "pad").await;
        task.abort();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
        assert!(status.sizes.iter().all(|size| !size.ends_with("x2")));
        assert_eq!(state.next_req_id.load(Ordering::Relaxed), revision);
        assert_eq!(*state.phase.read().await, "ready");
    }

    #[tokio::test]
    async fn status_exposes_realita_h3_and_rejects_unavailable_switch() {
        let paths = paths("h3-switch-check");
        let dir = paths.work_dir.clone();
        let state = NativeEngineState::new(paths);
        *state.phase.write().await = "ready".to_string();
        let snapshot = state.status_snapshot().await;
        assert_eq!(snapshot.video_engine, "vidu-s3");
        assert!(snapshot.video_engines.iter().any(|e| e.key == "vidu-s3"));
        let h3 = snapshot.video_engines.iter().find(|e| e.key == "h3").expect("h3 catalog entry");
        assert!(!h3.available);
        assert!(!h3.models_ready);

        let app = Router::new()
            .route("/api/avatar-live/engine", post(handle_engine))
            .with_state(state.clone());
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::new();
        let res = client
            .post(format!("http://{addr}/api/avatar-live/engine"))
            .json(&serde_json::json!({ "engine": "h3" }))
            .send()
            .await
            .unwrap();
        let status = res.status();
        let body = res.text().await.unwrap();
        task.abort();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(body.contains("Realita H3"), "unexpected body: {body}");
        assert_eq!(*state.phase.read().await, "ready");
    }

    #[tokio::test]
    async fn tryon_and_swap_status_routes_report_single_model_and_vsr_flag() {
        let paths = paths("tryon-swap-status");
        let dir = paths.work_dir.clone();
        let state = NativeEngineState::new(paths);
        let app = Router::new()
            .route("/api/tryon/status", get(handle_tryon_status))
            .route("/api/tryon/run", post(handle_tryon_run))
            .route("/api/swap/status", get(handle_swap_status))
            .route("/api/swap/run", post(handle_swap_run))
            .with_state(state);
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::new();

        let tryon: serde_json::Value = client
            .get(format!("http://{addr}/api/tryon/status"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(tryon["models"].as_array().unwrap().len(), 1);
        assert_eq!(tryon["models"][0]["id"], "wearact-480p");
        assert_eq!(tryon["vsr_available"], false);

        let swap: serde_json::Value = client
            .get(format!("http://{addr}/api/swap/status"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(swap["models"].as_array().unwrap().len(), 1);
        assert_eq!(swap["models"][0]["id"], "loxi-edit-fp8");
        assert_eq!(swap["default_resolution"], "480p_rt");

        let tryon_run = client
            .post(format!("http://{addr}/api/tryon/run"))
            .send()
            .await
            .unwrap();
        assert_eq!(tryon_run.status(), StatusCode::SERVICE_UNAVAILABLE);

        let swap_run = client
            .post(format!("http://{addr}/api/swap/run"))
            .send()
            .await
            .unwrap();
        assert_eq!(swap_run.status(), StatusCode::SERVICE_UNAVAILABLE);

        task.abort();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // A subprocess with a real stdin/stdout handshake, but no CUDA or model load.
    #[cfg(windows)]
    fn test_engine(paths: &mut EnginePaths, width: u32, height: u32, fps: u32) {
        paths.engine_path = paths.work_dir.join("fixture.cmd");
        let ready = serde_json::json!({"event":"ready","width":width,"height":height,"fps":fps});
        std::fs::write(&paths.engine_path, format!(
            "@echo off\r\nif exist \"%~dp0fail-once\" (\r\n del \"%~dp0fail-once\"\r\n echo {{\"event\":\"error\",\"message\":\"fixture failure\"}}\r\n exit /b 1\r\n)\r\necho {ready}\r\nset /p request=\r\n"
        )).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn worker_rejects_missing_scale_or_invalid_handshake() {
        let mut paths = paths("worker-ready");
        let start = |p: &EnginePaths, scale| NativeWorker::spawn(
            &p.engine_path, &p.model_root, &p.image_path, &p.work_dir, 288, 512, scale, &[]
        );
        test_engine(&mut paths, 288, 512, 24);
        assert!(start(&paths, 1).is_ok());
        assert!(start(&paths, 2).is_err(), "missing NanoVSR must not run 1x");
        test_engine(&mut paths, 576, 1024, 24);
        assert!(start(&paths, 1).is_err(), "mismatched output dimensions");
        test_engine(&mut paths, 288, 512, 30);
        assert!(start(&paths, 1).is_err(), "unsupported FPS");
        std::fs::remove_dir_all(&paths.work_dir).unwrap();
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn failure_restores_prior_worker_poster_and_idle() {
        let mut paths = paths("rollback");
        test_engine(&mut paths, 288, 512, 24);
        let dir = paths.work_dir.clone();
        let old = NativeWorker::spawn(
            &paths.engine_path, &paths.model_root, &paths.image_path, &dir, 288, 512, 1, &[]
        ).unwrap();
        let st = NativeEngineState::new(paths);
        *st.worker.lock().await = Some(old);
        *st.idle_loop.write().await = Some(RenderedClip {
            width: 288, height: 512, frames_rgb: vec![vec![99]], frames_pcm: vec![vec![0]]
        });
        let poster = st.portrait_png.read().await.clone();
        std::fs::write(&poster, b"last good").unwrap();
        *st.phase.write().await = "ready".into();
        let app = Router::new().route("/portrait", post(handle_portrait)).with_state(st.clone());
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async { axum::serve(listener, app).await.unwrap() });
        let mut bytes = std::io::Cursor::new(Vec::new());
        image::RgbImage::new(32, 56).write_to(&mut bytes, image::ImageFormat::Png).unwrap();
        // First fail the replacement handshake, then fail promotion of a valid image.
        std::fs::write(dir.join("fail-once"), b"1").unwrap();
        for i in 0..2 {
            if i == 1 { std::fs::create_dir(dir.join("applied_portrait.bin")).unwrap(); }
            let res = post_image(addr, Some(bytes.get_ref()), "288", "pad").await;
            assert_eq!(res.status(), StatusCode::INTERNAL_SERVER_ERROR);
            assert_eq!(*st.phase.read().await, "ready", "old worker restored on failure {i}");
            assert_eq!(*st.portrait_png.read().await, poster);
            assert_eq!(std::fs::read(&poster).unwrap(), b"last good");
            assert!(st.worker.lock().await.as_mut().unwrap().is_alive());
            assert_eq!(st.idle_loop.read().await.as_ref().unwrap().frames_rgb[0], [99]);
        }
        *st.worker.lock().await = None;
        task.abort();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn idle_merge_keeps_frames_and_reuses_body_allocations() {
        check_idle_merge(4, 8, 13);
    }

    #[test]
    #[ignore = "manual 288x512 and 576x1024 CPU memory benchmark"]
    fn benchmark_idle_stitch() {
        for (w, h) in [(288, 512), (576, 1024)] {
            check_idle_merge(w, h, 72);
        }
    }

    fn check_idle_merge(width: u32, height: u32, count: usize) {
        let bytes = (width * height * 3) as usize;
        let mut clips = Vec::new();
        let mut retained = Vec::new();
        for clip in 0..3 {
            let mut rgb = Vec::new();
            let mut pcm = Vec::new();
            for i in 0..count {
                let tag = (clip * count + i) as u8;
                let frame = vec![tag; bytes];
                let sound = vec![tag; 8000];
                if (CROSSFADE_FRAMES..count - CROSSFADE_FRAMES).contains(&i) {
                    retained.push((frame.as_ptr(), sound.as_ptr()));
                }
                rgb.push(frame);
                pcm.push(sound);
            }
            clips.push((rgb, pcm));
        }
        let start = Instant::now();
        let merged = merge_idle_clips(clips, width, height);
        let elapsed = start.elapsed();
        let mut body = 0;
        let mut moved = 0;
        let mut hash = Sha256::new();
        let span = count - CROSSFADE_FRAMES;
        assert_eq!(merged.frames_rgb.len(), 3 * span);
        assert_eq!(merged.frames_pcm.len(), 3 * span);
        for j in 0..3 * span {
            let (clip, f) = (j / span, j % span);
            let rgb = &merged.frames_rgb[j];
            let sound = &merged.frames_pcm[j];
            hash.update(rgb);
            hash.update(sound);
            if f < span - CROSSFADE_FRAMES {
                let tag = (clip * count + CROSSFADE_FRAMES + f) as u8;
                assert!(rgb.iter().all(|&v| v == tag));
                assert!(sound.iter().all(|&v| v == tag));
                moved += usize::from(retained[body] == (rgb.as_ptr(), sound.as_ptr()));
                body += 1;
            } else {
                let k = f - (span - CROSSFADE_FRAMES);
                let alpha = (k + 1) as f32 / (CROSSFADE_FRAMES + 1) as f32;
                let tail = (clip * count + span + k) as f32;
                let head = (((clip + 1) % 3) * count + k) as f32;
                let value = ((1.0 - alpha) * tail + alpha * head).round() as u8;
                assert!(rgb.iter().all(|&v| v == value));
                assert!(sound.iter().all(|&v| v == 0));
            }
        }
        eprintln!("idle {width}x{height} merge={elapsed:?} reused={moved}/{body} saved={}B hash={:x}",
            moved * (bytes + 8000), hash.finalize());
        assert_eq!(moved, body, "unmodified frame data must be moved, not copied");
    }

    fn build_multipart_video_job(
        boundary: &str,
        video_bytes: &[u8],
        ref_field: &str,
        ref_bytes: &[u8],
        extra_fields: &[(&str, &str)],
    ) -> Vec<u8> {
        let mut body = Vec::new();
        for (k, v) in extra_fields {
            body.extend_from_slice(
                format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").as_bytes(),
            );
        }
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"video\"; filename=\"input.mp4\"\r\nContent-Type: video/mp4\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(video_bytes);
        body.extend_from_slice(b"\r\n");
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{ref_field}\"; filename=\"ref.png\"\r\nContent-Type: image/png\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(ref_bytes);
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        body
    }

    fn real_amd_engine_paths(work_dir: PathBuf) -> EnginePaths {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent().unwrap()
            .parent().unwrap()
            .parent().unwrap()
            .to_path_buf();
        let bin = root.join("build").join("windows-amd").join("bin");
        let exe = |name: &str| {
            bin.join(if cfg!(target_os = "windows") { format!("{name}.exe") } else { name.to_string() })
        };
        EnginePaths {
            engine_path: exe("vidu_generate"),
            h3_engine_path: Some(exe("h3_stream_daemon")),
            h3_worker_script: Some(root.join("engines").join("amd").join("h3").join("scripts").join("h3_live_worker.py")),
            h3_model_root: root.join("models").join("SenseNova-Realita-V1.0-Comfyui"),
            wearact_engine_path: Some(exe("wearact_native")),
            wearact_model_root: root.join("models").join("wearact-480p-fp8"),
            loxi_engine_path: Some(exe("loxi_native")),
            loxi_model_root: root.join("models").join("Loxi-Edit-FP8"),
            nanovsr_engine_path: Some(exe("nanovsr_upscale")),
            presets_dir: Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("resources").join("presets")),
            model_root: root.join("models").join("avatar-mini-int4"),
            image_path: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("resources").join("portrait.png"),
            work_dir,
            initial_video_engine: "vidu-s3".to_string(),
        }
    }

    #[tokio::test]
    #[ignore = "requires local Windows AMD binaries and downloaded 4-model weights"]
    async fn e2e_amd_desktop_backend_swap_and_status() {
        let work_dir = std::env::temp_dir().join(format!("locavatar-e2e-swap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&work_dir);
        std::fs::create_dir_all(&work_dir).unwrap();
        let paths = real_amd_engine_paths(work_dir.clone());
        let st = NativeEngineState::new(paths.clone());
        let app = Router::new()
            .route("/api/avatar-live/status", get(handle_status))
            .route("/api/tryon/status", get(handle_tryon_status))
            .route("/api/swap/status", get(handle_swap_status))
            .route("/api/swap/run", post(handle_swap_run))
            .route("/api/swap/job/:job_id/:filename", get(handle_swap_job_file))
            .layer(DefaultBodyLimit::max(256 * 1024 * 1024))
            .with_state(st);
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::builder().timeout(std::time::Duration::from_secs(300)).build().unwrap();

        // 1. Check Live Avatar status exposes BOTH S3 and Realita H3 as available
        let av: serde_json::Value = client
            .get(format!("http://{addr}/api/avatar-live/status"))
            .send().await.unwrap().json().await.unwrap();
        eprintln!("[E2E] avatar-live/status: {av}");
        let engines = av["video_engines"].as_array().unwrap();
        assert!(engines.iter().any(|e| e["key"] == "vidu-s3" && e["available"] == true), "vidu-s3 must be available");
        assert!(engines.iter().any(|e| e["key"] == "h3" && e["available"] == true), "h3 must be available");

        // 2. Check Try-On & Swap statuses report available + vsr_available
        let tryon_st: serde_json::Value = client
            .get(format!("http://{addr}/api/tryon/status"))
            .send().await.unwrap().json().await.unwrap();
        eprintln!("[E2E] tryon/status: {tryon_st}");
        assert_eq!(tryon_st["available"], true);
        assert_eq!(tryon_st["vsr_available"], true);

        let swap_st: serde_json::Value = client
            .get(format!("http://{addr}/api/swap/status"))
            .send().await.unwrap().json().await.unwrap();
        eprintln!("[E2E] swap/status: {swap_st}");
        assert_eq!(swap_st["available"], true);
        assert_eq!(swap_st["vsr_available"], true);

        // 3. Create a short 17-frame MP4 from portrait.png via ffmpeg and run real POST /api/swap/run
        let input_mp4 = work_dir.join("in_swap.mp4");
        let ffmpeg = if Path::new(r"C:\ffmpeg\bin\ffmpeg.exe").is_file() {
            r"C:\ffmpeg\bin\ffmpeg.exe"
        } else {
            "ffmpeg"
        };
        let status = std::process::Command::new(ffmpeg)
            .args([
                "-y", "-v", "error", "-loop", "1", "-i", &paths.image_path.to_string_lossy(),
                "-t", "0.75", "-r", "24", "-vf", "scale=384:672",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", &input_mp4.to_string_lossy(),
            ])
            .status().unwrap();
        assert!(status.success(), "ffmpeg failed to create sample mp4");
        let video_bytes = std::fs::read(&input_mp4).unwrap();
        let ref_bytes = std::fs::read(&paths.image_path).unwrap();

        let boundary = "locavatar-e2e-swap-bnd";
        let body = build_multipart_video_job(
            boundary,
            &video_bytes,
            "ref",
            &ref_bytes,
            &[("resolution", "480p_rt"), ("max_frames", "17"), ("vsr", "none"), ("seed", "42")],
        );
        let resp = client
            .post(format!("http://{addr}/api/swap/run"))
            .header("content-type", format!("multipart/form-data; boundary={boundary}"))
            .body(body)
            .send().await.unwrap();
        let code = resp.status();
        let json: serde_json::Value = resp.json().await.unwrap();
        eprintln!("[E2E] POST /api/swap/run ({code}): {json}");
        assert_eq!(code, StatusCode::OK);
        let out_url = json["output_url"].as_str().unwrap();
        let mp4_resp = client.get(format!("http://{addr}{out_url}")).send().await.unwrap();
        assert_eq!(mp4_resp.status(), StatusCode::OK);
        let mp4_bytes = mp4_resp.bytes().await.unwrap();
        assert!(mp4_bytes.len() > 10_000, "output mp4 too small: {}", mp4_bytes.len());
        eprintln!("[E2E] GET {out_url}: OK ({} bytes)", mp4_bytes.len());

        task.abort();
        let _ = std::fs::remove_dir_all(&work_dir);
    }

    #[tokio::test]
    #[ignore = "requires local Windows AMD binaries, WearAct weights, and default_cond.safetensors"]
    async fn e2e_amd_desktop_backend_tryon() {
        let work_dir = std::env::temp_dir().join(format!("locavatar-e2e-tryon-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&work_dir);
        std::fs::create_dir_all(&work_dir).unwrap();
        let paths = real_amd_engine_paths(work_dir.clone());
        let st = NativeEngineState::new(paths.clone());
        let app = Router::new()
            .route("/api/tryon/status", get(handle_tryon_status))
            .route("/api/tryon/run", post(handle_tryon_run))
            .route("/api/tryon/job/:job_id/:filename", get(handle_tryon_job_file))
            .layer(DefaultBodyLimit::max(256 * 1024 * 1024))
            .with_state(st);
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::builder().timeout(std::time::Duration::from_secs(300)).build().unwrap();

        let input_mp4 = work_dir.join("in_tryon.mp4");
        let ffmpeg = if Path::new(r"C:\ffmpeg\bin\ffmpeg.exe").is_file() {
            r"C:\ffmpeg\bin\ffmpeg.exe"
        } else {
            "ffmpeg"
        };
        let status = std::process::Command::new(ffmpeg)
            .args([
                "-y", "-v", "error", "-loop", "1", "-i", &paths.image_path.to_string_lossy(),
                "-t", "0.6", "-r", "22", "-vf", "scale=480:832",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", &input_mp4.to_string_lossy(),
            ])
            .status().unwrap();
        assert!(status.success(), "ffmpeg failed to create tryon sample mp4");
        let video_bytes = std::fs::read(&input_mp4).unwrap();
        let ref_bytes = std::fs::read(&paths.image_path).unwrap();

        let boundary = "locavatar-e2e-tryon-bnd";
        let body = build_multipart_video_job(
            boundary,
            &video_bytes,
            "garment",
            &ref_bytes,
            &[("resolution", "480x832"), ("max_frames", "13"), ("vsr", "none"), ("seed", "42")],
        );
        let resp = client
            .post(format!("http://{addr}/api/tryon/run"))
            .header("content-type", format!("multipart/form-data; boundary={boundary}"))
            .body(body)
            .send().await.unwrap();
        let code = resp.status();
        let text = resp.text().await.unwrap();
        eprintln!("[E2E] POST /api/tryon/run ({code}): {text}");
        assert_eq!(code, StatusCode::OK, "tryon failed: {text}");
        let json: serde_json::Value = serde_json::from_str(&text).unwrap();
        let out_url = json["output_url"].as_str().unwrap();
        let mp4_resp = client.get(format!("http://{addr}{out_url}")).send().await.unwrap();
        assert_eq!(mp4_resp.status(), StatusCode::OK);
        let mp4_bytes = mp4_resp.bytes().await.unwrap();
        assert!(mp4_bytes.len() > 10_000, "output mp4 too small: {}", mp4_bytes.len());
        eprintln!("[E2E] GET {out_url}: OK ({} bytes)", mp4_bytes.len());

        task.abort();
        let _ = std::fs::remove_dir_all(&work_dir);
    }

    #[test]
    fn pingpong_idle_clip_is_seamless() {
        let rgbs: Vec<Vec<u8>> = (0u8..5).map(|i| vec![i; 12]).collect();
        let pcms: Vec<Vec<u8>> = (0..5).map(|_| vec![0u8; 8000]).collect();
        let loop_clip = pingpong_idle_clip(rgbs, pcms, 2, 2);
        let tags: Vec<u8> = loop_clip.frames_rgb.iter().map(|f| f[0]).collect();
        assert_eq!(tags, vec![0, 1, 2, 3, 4, 3, 2, 1]);
        assert_eq!(loop_clip.frames_pcm.len(), 8);
    }
}
