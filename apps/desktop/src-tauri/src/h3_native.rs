//! Pure-native zero-Python SenseNova-Realita (H3) live worker adapter.
//!
//! Directly drives `h3_stream_daemon --daemon` over stdin/stdout JSON + raw RGB24,
//! handling model bundle resolution, Qwen3-VL BPE tokenization (`tokenizer.json`),
//! reference portrait preparation, and 32kHz/48kHz audio resampling natively in Rust.

use crate::worker::VideoChunk;
use image::imageops::FilterType;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};
use tokenizers::{AddedToken, Tokenizer};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

const FPS: u32 = 24;
const PCM_RATE: usize = 48000;
const PCM_SAMPLES_PER_FRAME: usize = PCM_RATE / (FPS as usize); // 2000 stereo frames
const PCM_BYTES_PER_FRAME: usize = PCM_SAMPLES_PER_FRAME * 4; // 8000 bytes
const MAX_WINDOW_FRAMES: usize = 12;

const H3_EXTRA_TOKENS: [(&str, u32); 7] = [
    ("<d>", 151669),
    ("</d>", 151670),
    ("<|cutoff|>", 151671),
    ("<|lyrics_start|>", 151672),
    ("<|lyrics_end|>", 151673),
    ("<|caption_start|>", 151674),
    ("<|caption_end|>", 151675),
];

const OFFICIAL_REFA2V_GLOBAL_PROMPT: &str = "subject_definitions:\n\
<Picture 1> serves as the visual and shot-planning reference for [Shot 1], establishing a candid unedited camera portrait of <Subject 1> facing the camera; it is not a literal video frame.\n\
<Subject 1> is defined as the person in <Picture 1>, strictly preserving identical facial features, hair, clothing, headwear, veils, glasses, accessories, and background.\n\
<Audio 1> is the complete source audio reused 1:1 as the target video's complete final audio track; it is a real human speaking clearly.\n\n\
summary:\n\
[reference generation + audio reuse] An unedited raw camera portrait frames <Subject 1> in the exact fixed composition of <Picture 1> with a completely clear, unobstructed lower frame, maintaining unchanged 1:1 playback of <Audio 1>.\n\n\
retention_analysis:\n\
<Picture 1> (shot-planning reference for [Shot 1]): fully_preserved - the framing, subject placement, clean unobstructed foreground and lower frame, background, and lighting remain strictly consistent; it is not a literal frame.\n\
<Subject 1> (appears in [Shot 1]): fully_preserved - facial identity, hair, outfit, headwear, veils, glasses, and any covering or accessory remain strictly intact.\n\
<Audio 1>: fully_copy - the entire source signal, including its layers, order, and timing, is the complete unchanged final track, with no sound added, removed, replaced, or redesigned.\n\n\
detailed_description:\n\
[Shot 1] Static Shot. Unedited raw live camera feed directly from the lens at eye level, with a completely clear, unobstructed lower frame showing only <Subject 1>'s clothing cleanly. <Subject 1> faces the camera with relaxed posture, subtle natural breathing, and accurate lip-sync matching <Audio 1>, while strictly keeping every garment, headwear, veil, accessory, and background element from <Picture 1> completely intact.\n\n\
overall_soundscape:\n\
The complete synchronized target soundtrack is kept unchanged as the final audio track, preserving the entire original signal with no added, removed, or redesigned sound.\n\n\
non_diegetic_music:\n\
N/A";

const OFFICIAL_REFA2V_MOTION_PROMPT: &str = "[Shot 1] Static Shot. Unedited raw camera feed with a completely clear, unobstructed lower frame. \
<Subject 1> stays in the exact pose and framing of <Picture 1>, strictly keeping all clothing, headwear, veils, and accessories intact, \
with subtle breathing and accurate lip-sync matching <Audio 1>.";

const OFFICIAL_IDLE_MOTION_PROMPT: &str = "[Shot 1] Static Shot. Unedited raw camera feed with a completely clear, unobstructed lower frame in silence. \
<Subject 1> stays calm and relaxed in the exact pose of <Picture 1>, strictly keeping all headwear, veils, and accessories intact, \
with a gently closed mouth, natural breathing, and minimal head movement.";

struct H3Bundle {
    dit: PathBuf,
    text_encoder: PathBuf,
    tokenizer: PathBuf,
    video_vae: PathBuf,
    condition_vae: PathBuf,
    audio_vae: Option<PathBuf>,
}

fn clean_path_str(p: &Path) -> String {
    let s = p.to_string_lossy().to_string();
    #[cfg(target_os = "windows")]
    if let Some(stripped) = s.strip_prefix(r"\\?\") {
        return stripped.to_string();
    }
    s
}

fn resolve_h3_bundle(root: &Path, prefer_nvfp4: bool) -> Result<H3Bundle, String> {
    let root = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let dit_candidates = [
        root.join("diffusion_models")
            .join("minimax_h3_sensenova_realita_v1_pruned_nvfp4_convrot.safetensors"),
        root.join("diffusion_models")
            .join("minimax_h3_sensenova_realita_v1_pruned_svdquant_nvfp4.safetensors"),
        root.join("diffusion_models")
            .join("minimax_h3_sensenova_realita_v1_pruned_int8_convrot.safetensors"),
    ];
    let dit = dit_candidates
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| format!("H3 DiT checkpoint not found under {}", root.join("diffusion_models").display()))?;

    let te_int8 = root
        .join("text_encoders")
        .join("qwen3vl_32b_minimax_h3_int8_convrot.safetensors");
    let te_nvfp4 = root
        .join("text_encoders")
        .join("qwen3vl_32b_minimax_h3_nvfp4_convrot.safetensors");
    let text_encoder = if prefer_nvfp4 {
        if te_nvfp4.is_file() {
            te_nvfp4
        } else if te_int8.is_file() {
            te_int8
        } else {
            return Err(format!("H3 Qwen3-VL text encoder not found under {}", root.join("text_encoders").display()));
        }
    } else if te_int8.is_file() {
        te_int8
    } else if te_nvfp4.is_file() {
        te_nvfp4
    } else {
        return Err(format!("H3 Qwen3-VL text encoder not found under {}", root.join("text_encoders").display()));
    };

    let tokenizer = root.join("tokenizer").join("tokenizer.json");
    if !tokenizer.is_file() {
        return Err(format!("H3 tokenizer.json not found: {}", tokenizer.display()));
    }

    let condition_vae = root.join("vae").join("minimax_h3_video_vae_fp16.safetensors");
    if !condition_vae.is_file() {
        return Err(format!("H3 video VAE not found: {}", condition_vae.display()));
    }

    let fast8_vae = root.join("vae").join("fast-8L").join("decoder.safetensors");
    let sol24_vae = root.join("vae").join("fast_h3_vae_noncausal_24l_bf16.safetensors");
    let video_vae = if fast8_vae.is_file() {
        fast8_vae
    } else if sol24_vae.is_file() {
        sol24_vae
    } else {
        condition_vae.clone()
    };

    let audio_vae_cand = root.join("vae").join("minimax_h3_audio_vae_fp32.safetensors");
    let audio_vae = audio_vae_cand.is_file().then_some(audio_vae_cand);

    Ok(H3Bundle {
        dit,
        text_encoder,
        tokenizer,
        video_vae,
        condition_vae,
        audio_vae,
    })
}

fn load_h3_tokenizer(path: &Path) -> Result<Tokenizer, String> {
    let mut tok = Tokenizer::from_file(path)
        .map_err(|e| format!("Failed to load H3 tokenizer {}: {e}", path.display()))?;
    let extra: Vec<AddedToken> = H3_EXTRA_TOKENS
        .iter()
        .map(|(s, _)| AddedToken::from((*s).to_string(), true))
        .collect();
    tok.add_special_tokens(&extra);
    for (token, expected) in H3_EXTRA_TOKENS {
        let tid = tok.token_to_id(token);
        let enc = tok
            .encode(token, false)
            .map_err(|e| format!("Tokenizer encode failed for {token}: {e}"))?;
        if tid != Some(expected) || enc.get_ids() != [expected] {
            return Err(format!(
                "H3 special token mismatch: {token} expected {expected}, got {:?} / {:?}",
                tid,
                enc.get_ids()
            ));
        }
    }
    Ok(tok)
}

fn sha256_file_hex(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Read {} failed: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    Ok(format!("{:x}", hasher.finalize()))
}

fn reference_canvas(width: u32, height: u32, budget: u64) -> (u32, u32) {
    let scale = (1.0f64).min((budget as f64 / ((width as f64) * (height as f64))).sqrt());
    let w = (((width as f64) * scale / 32.0).round() as u32 * 32).max(32);
    let h = (((height as f64) * scale / 32.0).round() as u32 * 32).max(32);
    (w, h)
}

fn resolve_ffmpeg_for(daemon_bin: &Path) -> PathBuf {
    if let Some(dir) = daemon_bin.parent() {
        let bundled = dir.join(if cfg!(target_os = "windows") { "ffmpeg.exe" } else { "ffmpeg" });
        if bundled.is_file() {
            return bundled;
        }
    }
    if let Some(env_ff) = std::env::var_os("FFMPEG_PATH").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(env_ff);
        if p.is_file() {
            return p;
        }
    }
    #[cfg(target_os = "windows")]
    {
        let p = PathBuf::from(r"C:\ffmpeg\bin\ffmpeg.exe");
        if p.is_file() {
            return p;
        }
    }
    PathBuf::from("ffmpeg")
}

fn decode_audio_tracks(
    ffmpeg: &Path,
    audio_path: Option<&Path>,
    total_frames: usize,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    let dur = (total_frames as f64) / (FPS as f64);
    let s32 = (((dur * 32000.0).ceil() as usize) + 799) / 800 * 800;
    let mut planar32 = vec![0f32; 2 * s32];
    let need48 = total_frames * PCM_BYTES_PER_FRAME;
    let mut pcm48 = vec![0u8; need48];

    let Some(ap) = audio_path.filter(|p| p.is_file()) else {
        let mut p32_bytes = Vec::with_capacity(planar32.len() * 4);
        for v in planar32 {
            p32_bytes.extend_from_slice(&v.to_le_bytes());
        }
        return Ok((p32_bytes, pcm48));
    };

    let mut cmd32 = Command::new(ffmpeg);
    cmd32.args([
        "-v", "error", "-i", &ap.to_string_lossy(), "-t", &format!("{dur:.6}"),
        "-map", "0:a:0", "-ar", "32000", "-ac", "2", "-f", "f32le", "-",
    ]);
    #[cfg(target_os = "windows")]
    cmd32.creation_flags(0x08000000);
    let out32 = cmd32.output().map_err(|e| format!("ffmpeg 32k decode failed: {e}"))?;
    if !out32.status.success() {
        return Err(format!(
            "ffmpeg 32k decode error: {}",
            String::from_utf8_lossy(&out32.stderr).trim()
        ));
    }
    let frames32 = (out32.stdout.len() / 8).min(s32);
    for i in 0..frames32 {
        let l = f32::from_le_bytes(out32.stdout[i * 8..i * 8 + 4].try_into().unwrap());
        let r = f32::from_le_bytes(out32.stdout[i * 8 + 4..i * 8 + 8].try_into().unwrap());
        planar32[i] = l;
        planar32[s32 + i] = r;
    }

    let mut cmd48 = Command::new(ffmpeg);
    cmd48.args([
        "-v", "error", "-i", &ap.to_string_lossy(), "-t", &format!("{dur:.6}"),
        "-map", "0:a:0", "-ar", "48000", "-ac", "2", "-f", "s16le", "-",
    ]);
    #[cfg(target_os = "windows")]
    cmd48.creation_flags(0x08000000);
    let out48 = cmd48.output().map_err(|e| format!("ffmpeg 48k decode failed: {e}"))?;
    if !out48.status.success() {
        return Err(format!(
            "ffmpeg 48k decode error: {}",
            String::from_utf8_lossy(&out48.stderr).trim()
        ));
    }
    let copy_n = out48.stdout.len().min(need48);
    pcm48[..copy_n].copy_from_slice(&out48.stdout[..copy_n]);

    let mut p32_bytes = Vec::with_capacity(planar32.len() * 4);
    for v in planar32 {
        p32_bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok((p32_bytes, pcm48))
}

fn upscale_rgb_lanczos(rgb: &[u8], count: usize, src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    if src_w == dst_w && src_h == dst_h {
        return rgb.to_vec();
    }
    let src_stride = (src_w as usize) * (src_h as usize) * 3;
    let dst_stride = (dst_w as usize) * (dst_h as usize) * 3;
    let mut out = Vec::with_capacity(count * dst_stride);
    for i in 0..count {
        let slice = &rgb[i * src_stride..(i + 1) * src_stride];
        if let Some(im) = image::RgbImage::from_raw(src_w, src_h, slice.to_vec()) {
            let resized = image::imageops::resize(&im, dst_w, dst_h, FilterType::Lanczos3);
            out.extend_from_slice(resized.as_raw());
        } else {
            out.resize(out.len() + dst_stride, 0);
        }
    }
    out
}

#[derive(Deserialize)]
struct DaemonEvent {
    event: Option<String>,
    status: Option<String>,
    frames: Option<usize>,
    rgb_bytes: Option<usize>,
    message: Option<String>,
    error: Option<String>,
}

pub struct NativeH3Session {
    child: Child,
    stdin: Arc<Mutex<ChildStdin>>,
    stdout: BufReader<ChildStdout>,
    diagnostics: Arc<Mutex<VecDeque<u8>>>,
    ffmpeg_bin: PathBuf,
    session_dir: PathBuf,
    base_request: serde_json::Value,
    motion_tokens: Vec<u32>,
    idle_motion_tokens: Vec<u32>,
    src_w: u32,
    src_h: u32,
    out_w: u32,
    out_h: u32,
    scale: u32,
}

impl NativeH3Session {
    pub fn spawn(
        daemon_bin: &Path,
        h3_model_root: &Path,
        image_path: &Path,
        work_dir: &Path,
        avatar_w: u32,
        avatar_h: u32,
        scale: u32,
    ) -> Result<Self, String> {
        if avatar_w % 32 != 0 || avatar_h % 32 != 0 {
            return Err(format!("H3 avatar size must be divisible by 32, got {avatar_w}x{avatar_h}"));
        }
        let scale = scale.max(1);
        let out_w = avatar_w * scale;
        let out_h = avatar_h * scale;

        let daemon_low = daemon_bin.to_string_lossy().to_ascii_lowercase();
        let is_amd_daemon = daemon_low.contains("win-amd") || daemon_low.contains("windows-amd");
        let bundle = resolve_h3_bundle(h3_model_root, !is_amd_daemon)?;
        let tok = load_h3_tokenizer(&bundle.tokenizer)?;
        let ffmpeg_bin = resolve_ffmpeg_for(daemon_bin);

        let work_abs = std::fs::canonicalize(work_dir).unwrap_or_else(|_| work_dir.to_path_buf());
        let session_dir = work_abs.join("h3-live-session");
        let cond_cache_dir = work_abs.join("h3-condition-cache");
        std::fs::create_dir_all(&session_dir).map_err(|e| format!("Create H3 session dir failed: {e}"))?;
        std::fs::create_dir_all(&cond_cache_dir).map_err(|e| format!("Create H3 cond cache dir failed: {e}"))?;

        // Prepare reference image RGB (matches h3_references.py Lanczos aspect-preserving canvas).
        let img = image::open(image_path)
            .map_err(|e| format!("Open H3 portrait {} failed: {e}", image_path.display()))?
            .to_rgb8();
        let ref_budget = ((avatar_w as u64) * (avatar_h as u64)).clamp(262_144, 1_032_192);
        let (rw, rh) = reference_canvas(img.width(), img.height(), ref_budget);
        let resized = image::imageops::resize(&img, rw, rh, FilterType::Lanczos3);
        let cond_rgb_path = session_dir.join("condition_0.rgb");
        std::fs::write(&cond_rgb_path, resized.as_raw())
            .map_err(|e| format!("Write condition_0.rgb failed: {e}"))?;

        // Build Qwen3-VL multimodal token stream & 3D M-RoPE positions (exact parity with h3_references.py).
        let mut ids: Vec<u32> = Vec::new();
        let mut tags: Vec<u8> = Vec::new();
        let prefix_enc = tok
            .encode("<Picture 1>: ", false)
            .map_err(|e| format!("Encode prefix failed: {e}"))?;
        ids.extend_from_slice(prefix_enc.get_ids());
        tags.resize(ids.len(), 1);

        let vision_start_id = tok
            .token_to_id("<|vision_start|>")
            .ok_or("Missing <|vision_start|> in H3 tokenizer")?;
        let image_pad_id = tok
            .token_to_id("<|image_pad|>")
            .ok_or("Missing <|image_pad|> in H3 tokenizer")?;
        let vision_end_id = tok
            .token_to_id("<|vision_end|>")
            .ok_or("Missing <|vision_end|> in H3 tokenizer")?;

        ids.push(vision_start_id);
        tags.push(0);
        let grid_h = (rh / 16) as usize;
        let grid_w = (rw / 16) as usize;
        let rows = (grid_h * grid_w) / 4;
        let span_start = ids.len();
        ids.extend(std::iter::repeat_n(image_pad_id, rows));
        tags.extend(std::iter::repeat_n(0u8, rows));
        ids.push(vision_end_id);
        tags.push(0);

        let prompt_enc = tok
            .encode(OFFICIAL_REFA2V_GLOBAL_PROMPT, false)
            .map_err(|e| format!("Encode global prompt failed: {e}"))?;
        ids.extend_from_slice(prompt_enc.get_ids());
        tags.extend(std::iter::repeat_n(1u8, prompt_enc.get_ids().len()));
        if ids.len() > 4096 {
            return Err(format!("H3 reference tokens ({}) exceed 4096 limit", ids.len()));
        }

        let mut positions: Vec<[usize; 3]> = Vec::with_capacity(ids.len());
        let mut cursor = 0usize;
        let mut i = 0usize;
        while i < ids.len() {
            if i == span_start {
                let mh = grid_h / 2;
                let mw = grid_w / 2;
                for j in 0..rows {
                    positions.push([cursor, cursor + j / mw, cursor + j % mw]);
                }
                cursor += mh.max(mw);
                i += rows;
            } else {
                positions.push([cursor, cursor, cursor]);
                cursor += 1;
                i += 1;
            }
        }

        let motion_tokens = tok
            .encode(OFFICIAL_REFA2V_MOTION_PROMPT, false)
            .map_err(|e| format!("Encode motion prompt failed: {e}"))?
            .get_ids()
            .to_vec();
        let idle_motion_tokens = tok
            .encode(OFFICIAL_IDLE_MOTION_PROMPT, false)
            .map_err(|e| format!("Encode idle motion prompt failed: {e}"))?
            .get_ids()
            .to_vec();

        let dit_name = bundle.dit.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let math_mode = if dit_name.to_ascii_lowercase().contains("nvfp4") {
            "nvfp4"
        } else {
            "int8"
        };
        let short_side = avatar_w.min(avatar_h);
        let use_reuse_kv = short_side >= 480;
        let sink_chunk_num = if short_side >= 480 { 0 } else { 1 };

        let img_hash = sha256_file_hex(image_path)?;
        let key_json = serde_json::json!({
            "dit": clean_path_str(&bundle.dit),
            "image": img_hash,
            "lora": "",
            "motion": OFFICIAL_REFA2V_MOTION_PROMPT,
            "prompt": OFFICIAL_REFA2V_GLOBAL_PROMPT,
            "sampler": "renoise",
            "steps": 4
        });
        let mut key_hasher = Sha256::new();
        key_hasher.update(key_json.to_string().as_bytes());
        let session_key = format!("{:x}", key_hasher.finalize())[..16].to_string();

        let mut models_obj = serde_json::json!({
            "dit": clean_path_str(&bundle.dit),
            "text_encoder": clean_path_str(&bundle.text_encoder),
            "video_vae": clean_path_str(&bundle.video_vae),
            "condition_vae": clean_path_str(&bundle.condition_vae),
        });
        if let Some(av) = &bundle.audio_vae {
            models_obj["audio_vae"] = serde_json::json!(clean_path_str(av));
        }

        let base_request = serde_json::json!({
            "prompt": OFFICIAL_REFA2V_GLOBAL_PROMPT,
            "effective_prompt": OFFICIAL_REFA2V_GLOBAL_PROMPT,
            "width": avatar_w,
            "height": avatar_h,
            "fps": FPS,
            "steps": 4,
            "schedule": "euler",
            "sampler": "renoise",
            "video_shift": 5.0,
            "audio_shift": 3.0,
            "pi_max_raw_t": 1.0,
            "pi_final_step_size_scale": 0.5,
            "math_mode": math_mode,
            "attention_backend": if is_amd_daemon { "flash-bf16" } else { "sage-int8" },
            "qwen_weight_loading": "mmap",
            "video_vae_tile_size": 16,
            "reuse_last_step_kv": use_reuse_kv,
            "sink_chunk_num": sink_chunk_num,
            "dit_weight_cache_mib": 10240,
            "dit_weight_cache_reserve_mib": 6144,
            "mlp_chunk_rows": 1024,
            "force_vae": true,
            "driving_audio": true,
            "stream_chunks": true,
            "skip_disk_rgb": true,
            "condition_cache_dir": clean_path_str(&cond_cache_dir),
            "output_dir": clean_path_str(&session_dir),
            "session_cache_key": session_key,
            "models": models_obj,
            "visual_conditions": [{
                "anchor": "reference",
                "kind": "image",
                "rgb": clean_path_str(&cond_rgb_path),
                "width": rw,
                "height": rh
            }],
            "tokens": ids,
            "text_tags": tags,
            "vision_spans": [{
                "condition_index": 0,
                "start": span_start,
                "grid_h": grid_h,
                "grid_w": grid_w,
                "rows": rows
            }],
            "qwen_positions": positions
        });

        let mut cmd = Command::new(daemon_bin);
        cmd.arg("--daemon")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(engine_dir) = daemon_bin.parent() {
            let mut paths = vec![engine_dir.to_path_buf()];
            if let Some(existing) = std::env::var_os("PATH") {
                paths.extend(std::env::split_paths(&existing));
            }
            if let Ok(joined) = std::env::join_paths(paths) {
                cmd.env("PATH", joined);
            }
            let tensile_dir = engine_dir.join("rocblas").join("library");
            if tensile_dir.is_dir() {
                cmd.env("ROCBLAS_TENSILE_LIBPATH", tensile_dir);
            }
        }
        #[cfg(target_os = "windows")]
        cmd.creation_flags(0x08000000);

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn h3_stream_daemon: {e}"))?;

        let diagnostics = Arc::new(Mutex::new(VecDeque::with_capacity(4096)));
        if let Some(mut stderr) = child.stderr.take() {
            let tail = diagnostics.clone();
            std::thread::spawn(move || {
                let mut buffer = [0u8; 1024];
                while let Ok(size) = stderr.read(&mut buffer) {
                    if size == 0 {
                        break;
                    }
                    if let Ok(mut bytes) = tail.lock() {
                        let discard = (bytes.len() + size).saturating_sub(4096);
                        bytes.drain(..discard);
                        bytes.extend(&buffer[..size]);
                    }
                }
            });
        }

        let mut stdin = child.stdin.take().ok_or("Missing h3_stream_daemon stdin")?;
        let stdout = child.stdout.take().ok_or("Missing h3_stream_daemon stdout")?;
        let mut reader = BufReader::new(stdout);

        // Ping daemon to verify startup health.
        if let Err(e) = stdin.write_all(b"{\"cmd\":\"ping\"}\n").and_then(|_| stdin.flush()) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("h3_stream_daemon ping write failed: {e}"));
        }
        let mut pong = String::new();
        let n = reader.read_line(&mut pong).map_err(|e| e.to_string())?;
        if n == 0 {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!(
                "h3_stream_daemon exited during startup{}",
                Self::diag_suffix(&diagnostics)
            ));
        }

        Ok(Self {
            child,
            stdin: Arc::new(Mutex::new(stdin)),
            stdout: reader,
            diagnostics,
            ffmpeg_bin,
            session_dir,
            base_request,
            motion_tokens,
            idle_motion_tokens,
            src_w: avatar_w,
            src_h: avatar_h,
            out_w,
            out_h,
            scale,
        })
    }

    fn diag_suffix(tail: &Mutex<VecDeque<u8>>) -> String {
        let Ok(bytes) = tail.lock() else {
            return String::new();
        };
        let data: Vec<u8> = bytes.iter().copied().collect();
        if data.is_empty() {
            String::new()
        } else {
            format!(": {}", String::from_utf8_lossy(&data).trim())
        }
    }

    pub fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    pub fn cancel_handle(&self) -> Arc<Mutex<ChildStdin>> {
        self.stdin.clone()
    }

    pub fn render_stream<F>(
        &mut self,
        id: u64,
        duration: f64,
        quiet: bool,
        seed: i64,
        audio_path: Option<&str>,
        mut on_chunk: F,
    ) -> Result<bool, String>
    where
        F: FnMut(VideoChunk) -> Result<(), String>,
    {
        let target_frames = ((duration * (FPS as f64)).round() as usize).max(1);
        let h3_frames = ((target_frames.saturating_sub(5) + 16) / 17 * 17 + 5).max(22);

        let ap = if quiet { None } else { audio_path.map(Path::new) };
        let (planar32_bytes, pcm48_bytes) = decode_audio_tracks(&self.ffmpeg_bin, ap, h3_frames)?;
        let pcm_file = self.session_dir.join(format!("turn_{id}.pcm.f32"));
        std::fs::write(&pcm_file, &planar32_bytes)
            .map_err(|e| format!("Write H3 turn PCM failed: {e}"))?;

        let mut turn_req = self.base_request.clone();
        turn_req["frames"] = serde_json::json!(h3_frames);
        turn_req["seed"] = serde_json::json!(seed);
        turn_req["source_audio_pcm"] = serde_json::json!(clean_path_str(&pcm_file));
        if quiet {
            turn_req["motion_prompt"] = serde_json::json!(OFFICIAL_IDLE_MOTION_PROMPT);
            turn_req["motion_tokens"] = serde_json::json!(&self.idle_motion_tokens);
        } else {
            turn_req["motion_prompt"] = serde_json::json!(OFFICIAL_REFA2V_MOTION_PROMPT);
            turn_req["motion_tokens"] = serde_json::json!(&self.motion_tokens);
        }

        let mut payload = serde_json::json!({
            "cmd": "run_request",
            "request": turn_req
        })
        .to_string();
        payload.push('\n');

        {
            let mut guard = self.stdin.lock().map_err(|e| e.to_string())?;
            guard.write_all(payload.as_bytes()).map_err(|e| e.to_string())?;
            guard.flush().map_err(|e| e.to_string())?;
        }

        let mut sent_frames = 0usize;
        let src_frame_bytes = (self.src_w as usize) * (self.src_h as usize) * 3;
        let out_frame_bytes = (self.out_w as usize) * (self.out_h as usize) * 3;
        let mut line = String::new();
        let mut stream_err: Option<String> = None;

        loop {
            line.clear();
            let n = self.stdout.read_line(&mut line).map_err(|e| e.to_string())?;
            if n == 0 {
                let _ = std::fs::remove_file(&pcm_file);
                return Err(format!(
                    "h3_stream_daemon terminated unexpectedly{}",
                    Self::diag_suffix(&self.diagnostics)
                ));
            }
            let Ok(ev) = serde_json::from_str::<DaemonEvent>(line.trim()) else {
                continue;
            };
            match ev.event.as_deref() {
                Some("chunk") => {
                    let rgb_bytes_len = ev.rgb_bytes.unwrap_or(0);
                    let chunk_frames = ev.frames.unwrap_or(0);
                    let mut chunk_rgb = vec![0u8; rgb_bytes_len];
                    if rgb_bytes_len > 0 {
                        self.stdout
                            .read_exact(&mut chunk_rgb)
                            .map_err(|e| format!("Unexpected EOF reading H3 chunk RGB: {e}"))?;
                    }
                    if stream_err.is_some() || sent_frames >= target_frames {
                        continue;
                    }
                    let usable = chunk_frames.min(target_frames - sent_frames);
                    let usable_rgb = if self.scale > 1 {
                        upscale_rgb_lanczos(
                            &chunk_rgb[..usable * src_frame_bytes],
                            usable,
                            self.src_w,
                            self.src_h,
                            self.out_w,
                            self.out_h,
                        )
                    } else {
                        chunk_rgb[..usable * src_frame_bytes].to_vec()
                    };

                    let mut offset = 0usize;
                    while offset < usable {
                        let take = MAX_WINDOW_FRAMES.min(usable - offset);
                        let sub_rgb = usable_rgb
                            [offset * out_frame_bytes..(offset + take) * out_frame_bytes]
                            .to_vec();
                        let pcm_start = (sent_frames + offset) * PCM_BYTES_PER_FRAME;
                        let sub_pcm = pcm48_bytes
                            [pcm_start..pcm_start + take * PCM_BYTES_PER_FRAME]
                            .to_vec();
                        if let Err(e) = on_chunk(VideoChunk {
                            count: take,
                            rgb: sub_rgb,
                            pcm: sub_pcm,
                        }) {
                            stream_err = Some(e);
                            break;
                        }
                        offset += take;
                    }
                    sent_frames += usable;
                }
                Some("done") => break,
                Some("error") => {
                    let _ = std::fs::remove_file(&pcm_file);
                    return Err(ev
                        .message
                        .or(ev.error)
                        .unwrap_or_else(|| "H3 daemon error".to_string()));
                }
                _ => {
                    if ev.status.as_deref() == Some("streaming_complete") {
                        break;
                    }
                }
            }
        }

        let _ = std::fs::remove_file(&pcm_file);
        if let Some(e) = stream_err {
            return Err(e);
        }
        Ok(false)
    }
}

impl Drop for NativeH3Session {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.stdin.lock() {
            let _ = guard.write_all(b"{\"cmd\":\"quit\"}\n");
            let _ = guard.flush();
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_canvas_aligns_to_32_within_budget() {
        let (w, h) = reference_canvas(768, 1344, 262_144);
        assert_eq!(w % 32, 0);
        assert_eq!(h % 32, 0);
        assert!(w >= 32 && h >= 32);
        assert!((w as u64) * (h as u64) <= 320_000);
    }

    #[test]
    fn decode_silence_audio_matches_frame_grid() {
        let (p32, p48) = decode_audio_tracks(Path::new("ffmpeg"), None, 22).unwrap();
        assert_eq!(p48.len(), 22 * PCM_BYTES_PER_FRAME);
        assert!(p32.len() >= 2 * 29600 * 4);
        assert_eq!(p32.len() % (2 * 800 * 4), 0);
    }
}
