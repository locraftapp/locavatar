use crate::asr::SenseVoiceAsr;
use crate::llm::{compose_reply, test_llm_connection, DialogueConfig};
use crate::portrait::{available_sizes, fit_portrait, parse_size_preset};
use crate::tts::{encode_wav_stereo_48k, MossTts, VoiceInfo, TTS_SAMPLE_RATE};
use crate::vad::{SileroVad, VAD_CHUNK};
use crate::worker::NativeWorker;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, Multipart, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use axum::Router;
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, Mutex, RwLock};
use tower_http::cors::CorsLayer;

const FPS: u64 = 24;
const IDLE_SEEDS: [i64; 3] = [43, 44, 45];
const CROSSFADE_FRAMES: usize = 5;

#[derive(Clone)]
pub struct EnginePaths {
    pub engine_path: PathBuf,
    pub model_root: PathBuf,
    pub image_path: PathBuf,
    pub work_dir: PathBuf,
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
    pub worker: Mutex<Option<NativeWorker>>,
    pub tts: Mutex<Option<MossTts>>,
    pub asr: Mutex<Option<SenseVoiceAsr>>,
    pub vad_path: PathBuf,
    pub idle_loop: RwLock<Option<RenderedClip>>,
    pub clone_drafts: Mutex<HashMap<String, CloneDraft>>,
    pub active_session: AtomicBool,
    pub next_req_id: AtomicU64,
    pub logs: Mutex<Vec<String>>,
}

impl NativeEngineState {
    pub fn new(paths: EnginePaths) -> Arc<Self> {
        let vad_path = paths.model_root.join("vad").join("silero_vad.onnx");
        let portrait_png = paths.work_dir.join("portrait_fitted.png");
        Arc::new(Self {
            paths,
            phase: RwLock::new("loading".to_string()),
            error: RwLock::new(None),
            size: RwLock::new("288x2".to_string()),
            fit: RwLock::new("pad".to_string()),
            avatar_dims: RwLock::new((288, 512)),
            output_dims: RwLock::new((576, 1024)),
            portrait_png: RwLock::new(portrait_png),
            current_voice: RwLock::new(String::new()),
            worker: Mutex::new(None),
            tts: Mutex::new(None),
            asr: Mutex::new(None),
            vad_path,
            idle_loop: RwLock::new(None),
            clone_drafts: Mutex::new(HashMap::new()),
            active_session: AtomicBool::new(false),
            next_req_id: AtomicU64::new(1),
            logs: Mutex::new(Vec::new()),
        })
    }

    pub async fn log(&self, msg: impl Into<String>) {
        let s = msg.into();
        let mut g = self.logs.lock().await;
        if g.len() >= 400 {
            g.remove(0);
        }
        g.push(s);
    }

    pub async fn initialize(&self) -> Result<(), String> {
        *self.phase.write().await = "loading".to_string();
        *self.error.write().await = None;

        std::fs::create_dir_all(&self.paths.work_dir).map_err(|e| e.to_string())?;
        let src_bytes = std::fs::read(&self.paths.image_path)
            .map_err(|e| format!("Read default portrait failed: {}", e))?;
        let size = self.size.read().await.clone();
        let fit = self.fit.read().await.clone();
        let out_png = self.paths.work_dir.join("portrait_fitted.png");

        let (aw, ah, ow, oh) = fit_portrait(&src_bytes, &out_png, &size, &fit)?;
        *self.avatar_dims.write().await = (aw, ah);
        *self.output_dims.write().await = (ow, oh);
        *self.portrait_png.write().await = out_png.clone();

        let (_, scale) = parse_size_preset(&size)?;
        self.log(format!("Spawning native vidu_generate worker ({}x{}, scale={})", aw, ah, scale)).await;

        let worker = NativeWorker::spawn(
            &self.paths.engine_path,
            &self.paths.model_root,
            &out_png,
            &self.paths.work_dir,
            aw,
            ah,
            scale,
            &[],
        )?;
        let w_w = worker.width;
        let w_h = worker.height;
        *self.output_dims.write().await = (w_w, w_h);
        *self.worker.lock().await = Some(worker);

        *self.phase.write().await = "generating_idle".to_string();
        self.log("Rendering 3 idle loop clips...").await;
        let idle = self.generate_idle_loop(w_w, w_h).await?;
        *self.idle_loop.write().await = Some(idle);

        let moss_dir = self.paths.model_root.join("tts").join("moss-tts-nano-onnx");
        let voices_dir = self.paths.work_dir.join("voices");
        self.log("Loading MOSS-TTS-Nano ONNX...").await;
        let tts = MossTts::load(&moss_dir, &voices_dir)?;
        *self.current_voice.write().await = tts.default_voice.clone();
        *self.tts.lock().await = Some(tts);

        let asr_dir = self.paths.model_root.join("asr").join("sensevoice-small-int8");
        self.log("Loading SenseVoice ASR ONNX...").await;
        let asr = SenseVoiceAsr::load(&asr_dir)?;
        *self.asr.lock().await = Some(asr);

        *self.phase.write().await = "ready".to_string();
        self.log("LocAvatar native engine ready.").await;
        Ok(())
    }

    async fn generate_idle_loop(&self, width: u32, height: u32) -> Result<RenderedClip, String> {
        let mut clips: Vec<(Vec<Vec<u8>>, Vec<Vec<u8>>)> = Vec::new();
        let frame_rgb_bytes = (width * height * 3) as usize;
        let frame_pcm_bytes = 8000usize;

        let mut worker_guard = self.worker.lock().await;
        let worker = worker_guard.as_mut().ok_or("Worker not running")?;

        for seed in IDLE_SEEDS {
            let id = self.next_req_id.fetch_add(1, Ordering::Relaxed);
            let mut rgbs = Vec::new();
            let mut pcms = Vec::new();
            worker.render_stream(id, 3.0, true, seed, None, |chunk| {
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
            if rgbs.len() > CROSSFADE_FRAMES * 2 {
                clips.push((rgbs, pcms));
            }
        }

        let mut merged_rgb = Vec::new();
        let mut merged_pcm = Vec::new();
        for (idx, (rgbs, pcms)) in clips.iter().enumerate() {
            let body_end = rgbs.len().saturating_sub(CROSSFADE_FRAMES);
            for f in CROSSFADE_FRAMES..body_end {
                merged_rgb.push(rgbs[f].clone());
                merged_pcm.push(pcms[f].clone());
            }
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

        Ok(RenderedClip {
            width,
            height,
            frames_rgb: merged_rgb,
            frames_pcm: merged_pcm,
        })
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
            busy: self.active_session.load(Ordering::Relaxed),
            configured_dialogue: false,
            sizes: available_sizes().into_iter().map(String::from).collect(),
            size,
            fit,
            avatar_width: aw,
            avatar_height: ah,
            output_width: ow,
            output_height: oh,
            voices,
            voice,
            server_clock_ms: now_ms,
        }
    }
}

pub async fn start_http_server(state: Arc<NativeEngineState>, port: u16) -> Result<(), String> {
    let app = Router::new()
        .route("/api/avatar-live/status", get(handle_status))
        .route("/api/avatar-live/poster", get(handle_poster))
        .route("/api/avatar-live/portrait", post(handle_portrait))
        .route("/api/avatar-live/voice", post(handle_voice))
        .route("/api/avatar-live/voice/clone", post(handle_voice_clone))
        .route("/api/avatar-live/voice/preview", post(handle_voice_preview))
        .route("/api/avatar-live/voice/save", post(handle_voice_save))
        .route("/api/avatar-live/llm/test", post(handle_llm_test))
        .route("/api/avatar-live/native-ws", get(handle_native_ws))
        .layer(DefaultBodyLimit::max(24 * 1024 * 1024))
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
        Ok(bytes) => ([(header::CONTENT_TYPE, "image/png")], bytes).into_response(),
        Err(_) => (StatusCode::NOT_FOUND, "Poster not found").into_response(),
    }
}

async fn handle_portrait(
    State(st): State<Arc<NativeEngineState>>,
    mut mp: Multipart,
) -> Response {
    let mut size = st.size.read().await.clone();
    let mut fit = st.fit.read().await.clone();
    let mut file_bytes: Option<Vec<u8>> = None;

    while let Ok(Some(field)) = mp.next_field().await {
        let name = field.name().unwrap_or_default().to_string();
        if name == "size" {
            if let Ok(v) = field.text().await {
                size = v;
            }
        } else if name == "fit" {
            if let Ok(v) = field.text().await {
                fit = v;
            }
        } else if name == "portrait" {
            if let Ok(b) = field.bytes().await {
                file_bytes = Some(b.to_vec());
            }
        }
    }

    let src = match file_bytes {
        Some(b) if !b.is_empty() => b,
        _ => match std::fs::read(&st.paths.image_path) {
            Ok(b) => b,
            Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        },
    };

    if let Err(e) = std::fs::write(st.paths.work_dir.join("uploaded_source.bin"), &src) {
        return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response();
    }

    *st.size.write().await = size.clone();
    *st.fit.write().await = fit.clone();
    *st.phase.write().await = "loading".to_string();

    let out_png = st.paths.work_dir.join("portrait_fitted.png");
    let (aw, ah, ow, oh) = match fit_portrait(&src, &out_png, &size, &fit) {
        Ok(dims) => dims,
        Err(e) => return (StatusCode::BAD_REQUEST, e).into_response(),
    };
    *st.avatar_dims.write().await = (aw, ah);
    *st.output_dims.write().await = (ow, oh);
    *st.portrait_png.write().await = out_png.clone();

    // Restart worker with new portrait size
    *st.worker.lock().await = None;
    let (_, scale) = parse_size_preset(&size).unwrap_or((288, 2));
    match NativeWorker::spawn(
        &st.paths.engine_path,
        &st.paths.model_root,
        &out_png,
        &st.paths.work_dir,
        aw,
        ah,
        scale,
        &[],
    ) {
        Ok(w) => {
            let ww = w.width;
            let wh = w.height;
            *st.output_dims.write().await = (ww, wh);
            *st.worker.lock().await = Some(w);
            *st.phase.write().await = "generating_idle".to_string();
            if let Ok(idle) = st.generate_idle_loop(ww, wh).await {
                *st.idle_loop.write().await = Some(idle);
            }
            *st.phase.write().await = "ready".to_string();
            Json(serde_json::json!({ "size": size, "fit": fit, "phase": "ready" })).into_response()
        }
        Err(e) => {
            *st.phase.write().await = "error".to_string();
            *st.error.write().await = Some(e.clone());
            (StatusCode::INTERNAL_SERVER_ERROR, e).into_response()
        }
    }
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
    if let Ok(mut reader) = hound::WavReader::new(std::io::Cursor::new(bytes)) {
        let spec = reader.spec();
        let ch = spec.channels as usize;
        let samples: Vec<f32> = match spec.sample_format {
            hound::SampleFormat::Int => {
                let max = (1i64 << (spec.bits_per_sample - 1)) as f32;
                reader
                    .samples::<i32>()
                    .filter_map(Result::ok)
                    .map(|s| s as f32 / max)
                    .collect()
            }
            hound::SampleFormat::Float => reader.samples::<f32>().filter_map(Result::ok).collect(),
        };
        let frames = samples.len() / ch.max(1);
        let mut stereo = Vec::with_capacity(frames * 2);
        for f in 0..frames {
            let l = samples[f * ch];
            let r = if ch > 1 { samples[f * ch + 1] } else { l };
            stereo.push(l);
            stereo.push(r);
        }
        if spec.sample_rate == TTS_SAMPLE_RATE {
            return Ok(stereo);
        }
        // Linear resample to 48kHz
        let out_frames = ((frames as f64) * (TTS_SAMPLE_RATE as f64) / (spec.sample_rate as f64)).round() as usize;
        let mut resampled = Vec::with_capacity(out_frames * 2);
        for i in 0..out_frames {
            let src_pos = (i as f64) * (spec.sample_rate as f64) / (TTS_SAMPLE_RATE as f64);
            let idx = (src_pos.floor() as usize).min(frames.saturating_sub(1));
            let frac = (src_pos - idx as f64) as f32;
            let next = (idx + 1).min(frames.saturating_sub(1));
            let l = stereo[idx * 2] * (1.0 - frac) + stereo[next * 2] * frac;
            let r = stereo[idx * 2 + 1] * (1.0 - frac) + stereo[next * 2 + 1] * frac;
            resampled.push(l);
            resampled.push(r);
        }
        return Ok(resampled);
    }
    Err("Please provide a WAV audio file for native voice cloning.".to_string())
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

#[derive(Deserialize)]
struct WsControlMsg {
    #[serde(rename = "type")]
    msg_type: String,
    language: Option<String>,
    llm: Option<DialogueConfig>,
}

async fn handle_native_ws(
    ws: WebSocketUpgrade,
    State(st): State<Arc<NativeEngineState>>,
) -> Response {
    ws.on_upgrade(move |socket| run_ws_session(socket, st))
}

async fn run_ws_session(socket: WebSocket, st: Arc<NativeEngineState>) {
    st.active_session.store(true, Ordering::Relaxed);
    let (mut ws_tx, mut ws_rx) = socket.split();
    let (out_tx, mut out_rx) = mpsc::channel::<Message>(64);

    let send_task = tokio::spawn(async move {
        while let Some(msg) = out_rx.recv().await {
            if ws_tx.send(msg).await.is_err() {
                break;
            }
        }
    });

    let mut vad = SileroVad::load(&st.vad_path).ok();
    let mut language = "zh".to_string();
    let mut llm_cfg: Option<DialogueConfig> = None;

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

    let idle_task = tokio::spawn(async move {
        let mut idx = 0usize;
        let mut interval = tokio::time::interval(std::time::Duration::from_micros(1_000_000 / FPS));
        while !stop_idle.load(Ordering::Relaxed) {
            interval.tick().await;
            if reply_flag.load(Ordering::Relaxed) {
                continue;
            }
            let guard = st_idle.idle_loop.read().await;
            if let Some(clip) = guard.as_ref() {
                if !clip.frames_rgb.is_empty() {
                    let f = idx % clip.frames_rgb.len();
                    let pkt = pack_av_frame(
                        clip.width,
                        clip.height,
                        &clip.frames_rgb[f],
                        &clip.frames_pcm[f],
                    );
                    if tx_idle.send(Message::Binary(pkt)).await.is_err() {
                        break;
                    }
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
                        let _ = out_tx.send(Message::Text(r#"{"type":"ready"}"#.to_string())).await;
                    } else if ctrl.msg_type == "stop" {
                        break;
                    }
                }
            }
            Message::Binary(pcm_bytes) => {
                for chunk in pcm_bytes.chunks_exact(2) {
                    let s = i16::from_le_bytes([chunk[0], chunk[1]]);
                    vad_buf.push(s);
                    if in_speech {
                        speech_buf.push(s);
                    }
                }

                while vad_buf.len() >= VAD_CHUNK {
                    let block: Vec<i16> = vad_buf.drain(..VAD_CHUNK).collect();
                    let is_speech = if let Some(v) = vad.as_mut() {
                        v.process_chunk(&block).unwrap_or(false)
                    } else {
                        let rms = (block.iter().map(|&x| (x as f32).powi(2)).sum::<f32>()
                            / (VAD_CHUNK as f32))
                            .sqrt();
                        rms > 300.0
                    };

                    if is_speech {
                        if !in_speech {
                            in_speech = true;
                            silence_samples = 0;
                            speech_buf.clear();
                            speech_buf.extend_from_slice(&block);
                            let _ = out_tx
                                .send(Message::Text(r#"{"type":"listening"}"#.to_string()))
                                .await;
                        }
                        silence_samples = 0;
                    } else if in_speech {
                        silence_samples += VAD_CHUNK;
                        if last_partial.elapsed().as_millis() > 350 && speech_buf.len() >= 4800 {
                            last_partial = Instant::now();
                            if let Some(asr) = st.asr.lock().await.as_mut() {
                                if let Ok(txt) = asr.transcribe(&speech_buf, &language) {
                                    if !txt.is_empty() {
                                        let ev = serde_json::json!({"type": "partial", "text": txt});
                                        let _ = out_tx.send(Message::Text(ev.to_string())).await;
                                    }
                                }
                            }
                        }

                        if silence_samples >= 6400 || speech_buf.len() >= 16000 * 12 {
                            in_speech = false;
                            let utterance = std::mem::take(&mut speech_buf);
                            let _ = out_tx
                                .send(Message::Text(r#"{"type":"endpoint"}"#.to_string()))
                                .await;

                            let mut user_text = String::new();
                            if let Some(asr) = st.asr.lock().await.as_mut() {
                                if let Ok(txt) = asr.transcribe(&utterance, &language) {
                                    user_text = txt;
                                }
                            }
                            if user_text.is_empty() {
                                let _ = out_tx
                                    .send(Message::Text(r#"{"type":"idle"}"#.to_string()))
                                    .await;
                                continue;
                            }

                            let ev_user = serde_json::json!({"type": "transcript", "text": user_text});
                            let _ = out_tx.send(Message::Text(ev_user.to_string())).await;

                            let t_llm0 = Instant::now();
                            let reply_text = if let Some(cfg) = llm_cfg.as_ref() {
                                compose_reply(cfg, &user_text, &language)
                                    .await
                                    .unwrap_or_else(|_| {
                                        if language == "zh" {
                                            "我听到了，请继续说。".to_string()
                                        } else {
                                            "I heard you, please go on.".to_string()
                                        }
                                    })
                            } else if language == "zh" {
                                format!("你说的是：{}", user_text)
                            } else {
                                format!("You said: {}", user_text)
                            };
                            let llm_ms = t_llm0.elapsed().as_millis();

                            let ev_reply = serde_json::json!({"type": "reply_text", "text": reply_text});
                            let _ = out_tx.send(Message::Text(ev_reply.to_string())).await;

                            let t_tts0 = Instant::now();
                            let voice_id = st.current_voice.read().await.clone();
                            let tts_pcm = {
                                let mut g = st.tts.lock().await;
                                match g.as_mut() {
                                    Some(tts) => tts.synthesize(&reply_text, &voice_id).unwrap_or_default(),
                                    None => Vec::new(),
                                }
                            };
                            let tts_ms = t_tts0.elapsed().as_millis();

                            if !tts_pcm.is_empty() {
                                let wav_bytes = encode_wav_stereo_48k(&tts_pcm).unwrap_or_default();
                                let wav_path = st.paths.work_dir.join("turn_audio.wav");
                                let _ = std::fs::write(&wav_path, wav_bytes);
                                let dur = (((tts_pcm.len() / 2) as f64 / (TTS_SAMPLE_RATE as f64) + 0.20) * 2.0)
                                    .ceil()
                                    / 2.0;
                                let dur = dur.clamp(1.0, 12.0);

                                playing_reply.store(true, Ordering::Relaxed);
                                let t_vidu0 = Instant::now();
                                let mut first_window_ms: Option<u128> = None;
                                let mut total_frames = 0usize;

                                if let Some(worker) = st.worker.lock().await.as_mut() {
                                    let req_id = st.next_req_id.fetch_add(1, Ordering::Relaxed);
                                    let ww = worker.width;
                                    let wh = worker.height;
                                    let frame_rgb = (ww * wh * 3) as usize;
                                    let frame_pcm = 8000usize;
                                    let wav_str = wav_path.to_string_lossy().to_string();

                                    let _ = worker.render_stream(
                                        req_id,
                                        dur,
                                        false,
                                        42,
                                        Some(&wav_str),
                                        |chunk| {
                                            if first_window_ms.is_none() {
                                                let fw = t_vidu0.elapsed().as_millis();
                                                first_window_ms = Some(fw);
                                                let ev = serde_json::json!({
                                                    "type": "speaking",
                                                    "llm_ms": llm_ms,
                                                    "tts_ms": tts_ms,
                                                    "vidu_first_ms": fw
                                                });
                                                let _ = out_tx.try_send(Message::Text(ev.to_string()));
                                            }
                                            for f in 0..chunk.count {
                                                let r0 = f * frame_rgb;
                                                let r1 = r0 + frame_rgb;
                                                let p0 = f * frame_pcm;
                                                let p1 = p0 + frame_pcm;
                                                if r1 <= chunk.rgb.len() {
                                                    let pcm_slice = if p1 <= chunk.pcm.len() {
                                                        &chunk.pcm[p0..p1]
                                                    } else {
                                                        &[]
                                                    };
                                                    let pkt = pack_av_frame(ww, wh, &chunk.rgb[r0..r1], pcm_slice);
                                                    let _ = out_tx.try_send(Message::Binary(pkt));
                                                    total_frames += 1;
                                                }
                                            }
                                            Ok(())
                                        },
                                    );
                                }

                                let render_ms = t_vidu0.elapsed().as_millis();
                                let ev_done = serde_json::json!({
                                    "type": "rendered",
                                    "render_ms": render_ms,
                                    "total_frames": total_frames
                                });
                                let _ = out_tx.send(Message::Text(ev_done.to_string())).await;
                                playing_reply.store(false, Ordering::Relaxed);
                            }

                            let _ = out_tx.send(Message::Text(r#"{"type":"idle"}"#.to_string())).await;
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
    st.active_session.store(false, Ordering::Relaxed);
}
