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
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use tauri::async_runtime::JoinHandle;
use tauri::{Manager, State};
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
}

#[derive(Serialize)]
pub struct DefaultPaths {
    pub project_root: String,
    pub model_root: String,
    pub work_dir: String,
    pub engine_path: String,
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

        #[cfg(target_os = "windows")]
        {
            let mut ps = Command::new("powershell");
            ps.args([
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_VideoController | Where-Object { $_.Name -notmatch 'Virtual|Remote|Basic' } | Select-Object -First 1).Name",
            ]);
            ps.creation_flags(0x08000000);
            if let Ok(out) = ps.output() {
                if out.status.success() {
                    let gpu = String::from_utf8_lossy(&out.stdout).trim().to_string();
                    if !gpu.is_empty() {
                        let backend = if gpu.to_ascii_lowercase().contains("amd")
                            || gpu.to_ascii_lowercase().contains("radeon")
                        {
                            if std::env::var("HIP_PATH").is_ok()
                                || std::env::var("HIP_PATH_62").is_ok()
                                || Path::new(r"C:\Program Files\AMD\ROCm\6.2\bin\amdhip64_6.dll").is_file()
                            {
                                "AMD ROCm HIP"
                            } else {
                                "AMD / DirectML / ONNX"
                            }
                        } else if gpu.to_ascii_lowercase().contains("intel") {
                            "Intel / DirectML / ONNX"
                        } else {
                            "Windows GPU / ONNX"
                        };
                        return (gpu, backend.to_string());
                    }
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
fn get_default_paths() -> DefaultPaths {
    let root = find_project_root();
    let model_root = root.join("models").join("avatar-mini-int4");
    let work_dir = root.join(".locavatar-work");
    let engine_path = if cfg!(target_os = "windows") {
        let amd = root.join("build").join("windows-amd").join("bin").join("vidu_generate.exe");
        if amd.is_file() {
            amd
        } else {
            root.join("build").join("vidu_generate.exe")
        }
    } else {
        root.join("build-sm75").join("vidu_generate")
    };
    let image_path = {
        let p1 = root.join("assets").join("demo").join("avatar_example_image.png");
        if p1.is_file() {
            p1
        } else {
            root.join("assets").join("portrait.png")
        }
    };
    DefaultPaths {
        project_root: root.to_string_lossy().to_string(),
        model_root: model_root.to_string_lossy().to_string(),
        work_dir: work_dir.to_string_lossy().to_string(),
        engine_path: engine_path.to_string_lossy().to_string(),
        image_path: image_path.to_string_lossy().to_string(),
    }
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
fn inspect_models_grouped(model_root: String) -> Vec<ModelModuleStatus> {
    let root = {
        let p = PathBuf::from(model_root.trim());
        if p.is_absolute() {
            p
        } else {
            find_project_root().join(p)
        }
    };

    vec![
        ModelModuleStatus {
            id: "video".to_string(),
            name_zh: "视频生成".to_string(),
            name_en: "Video Generation".to_string(),
            subtitle_zh: "数字人视频驱动主干与编解码器（支持多代模型扩展）".to_string(),
            subtitle_en: "Avatar video generation backbones and their VAE / encoder suites".to_string(),
            families: vec![
                build_family(
                    &root,
                    "vidu-s3",
                    "Vidu-S3 Avatar Mini",
                    "当前实时口型同步视频生成架构（INT4 Backbone + Refiner + LightVAE）",
                    "Current real-time audio-driven avatar video architecture (INT4 Backbone + Refiner + LightVAE)",
                    "active",
                    &[
                        ("vidu-s3-diffusion", "Diffusion Backbone & Refiner", "Backbone", "diffusion_models"),
                        ("vidu-s3-vae", "Video & Audio VAE", "VAE", "vae"),
                        ("vidu-s3-text", "Text Encoders (T5-Gemma 9B INT4)", "Text Encoder", "text_encoders"),
                        ("vidu-s3-audio", "Audio Encoders (Wav2Vec2)", "Audio Encoder", "audio_encoders"),
                    ],
                ),
                build_family(
                    &root,
                    "minimax-h3",
                    "MiniMax-H3",
                    "下一代交互视频生成架构（预留 H3 Backbone / VAE / 编码器模块）",
                    "Next-gen interactive video generation suite (reserved for H3 Backbone / VAE / Encoders)",
                    "planned",
                    &[
                        ("h3-diffusion", "H3 Diffusion Backbone", "Backbone", "h3/diffusion_models"),
                        ("h3-vae", "H3 Video VAE", "VAE", "h3/vae"),
                        ("h3-text", "H3 Text Encoder", "Text Encoder", "h3/text_encoders"),
                        ("h3-audio", "H3 Audio Encoder", "Audio Encoder", "h3/audio_encoders"),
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
fn inspect_models(model_root: String) -> Vec<ModelComponentStatus> {
    inspect_models_grouped(model_root)
        .into_iter()
        .flat_map(|m| m.families)
        .filter(|f| f.status == "active")
        .flat_map(|f| f.components)
        .collect()
}

// ---- Standalone MOSS TTS & Voice Cloning (Zero server required) ----

async fn ensure_moss_loaded(
    moss_state: &SharedMoss,
    model_root: &str,
    work_dir: &str,
) -> Result<(), String> {
    let moss_dir = resolve_moss_dir(model_root);
    let voices_dir = resolve_work_voices_dir(work_dir);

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
    moss_state: State<'_, SharedMoss>,
    model_root: String,
    work_dir: String,
) -> Result<MossVoiceCatalog, String> {
    let moss_dir = resolve_moss_dir(&model_root);
    let voices_dir = resolve_work_voices_dir(&work_dir);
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
    moss_state: State<'_, SharedMoss>,
    model_root: String,
    work_dir: String,
    audio_bytes: Vec<u8>,
) -> Result<CloneDraftResult, String> {
    let moss_arc = moss_state.inner().clone();
    ensure_moss_loaded(&moss_arc, &model_root, &work_dir).await?;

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
    moss_state: State<'_, SharedMoss>,
    model_root: String,
    work_dir: String,
    clone_id: String,
    text: String,
) -> Result<Vec<u8>, String> {
    let moss_arc = moss_state.inner().clone();
    ensure_moss_loaded(&moss_arc, &model_root, &work_dir).await?;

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
    moss_state: State<'_, SharedMoss>,
    model_root: String,
    work_dir: String,
    voice_id: String,
    text: String,
) -> Result<Vec<u8>, String> {
    let moss_arc = moss_state.inner().clone();
    ensure_moss_loaded(&moss_arc, &model_root, &work_dir).await?;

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
    moss_state: State<'_, SharedMoss>,
    model_root: String,
    work_dir: String,
    clone_id: String,
    name: String,
) -> Result<SaveCloneResult, String> {
    let moss_arc = moss_state.inner().clone();
    ensure_moss_loaded(&moss_arc, &model_root, &work_dir).await?;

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
    moss_state: State<'_, SharedMoss>,
    model_root: String,
    work_dir: String,
    voice_id: String,
) -> Result<Vec<VoiceInfo>, String> {
    let moss_dir = resolve_moss_dir(&model_root);
    let voices_dir = resolve_work_voices_dir(&work_dir);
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
        .invoke_handler(tauri::generate_handler![
            get_platform_info,
            get_default_paths,
            get_default_poster,
            inspect_models,
            inspect_models_grouped,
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
