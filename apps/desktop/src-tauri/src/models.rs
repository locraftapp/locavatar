//! Model provisioning: manifest parsing, on-disk status, resumable downloads.
//!
//! The manifest is generated from the Hugging Face tree API and shipped as a
//! bundle resource (`resources/model-manifest.json`). It only lists the files
//! the `app` branch actually references — the int4/int8 variant set — so the
//! nvfp4 weights (≈12.6 GB) are deliberately absent.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

pub const MANIFEST_FILE: &str = "model-manifest.json";
pub const H3_MANIFEST_FILE: &str = "h3-model-manifest.json";
pub const WEARACT_MANIFEST_FILE: &str = "wearact-model-manifest.json";
pub const LOXI_MANIFEST_FILE: &str = "loxi-model-manifest.json";
pub const MACOS_MLX_MANIFEST_FILE: &str = "model-manifest-macos-mlx.json";
pub const MACOS_MLX_H3_MANIFEST_FILE: &str = "h3-model-manifest-macos-mlx.json";
pub const MACOS_MLX_WEARACT_MANIFEST_FILE: &str = "wearact-model-manifest-macos-mlx.json";
pub const MACOS_MLX_LOXI_MANIFEST_FILE: &str = "loxi-model-manifest-macos-mlx.json";

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Manifest {
    pub schema: u32,
    pub repo: String,
    pub revision: String,
    #[serde(default)]
    pub variant: Option<String>,
    pub total_bytes: u64,
    pub components: Vec<Component>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Component {
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub required: bool,
    pub size_bytes: u64,
    pub files: Vec<FileEntry>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FileEntry {
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

impl Manifest {
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("read manifest {}: {e}", path.display()))?;
        serde_json::from_str(&raw).map_err(|e| format!("parse manifest: {e}"))
    }

    pub fn component(&self, id: &str) -> Option<&Component> {
        self.components.iter().find(|c| c.id == id)
    }

    /// Resolve one file to its download URL (HF `/resolve/<rev>/<path>`),
    /// respecting `HF_ENDPOINT` mirror override when configured (matching `locraft-app`).
    pub fn file_url(&self, file: &FileEntry) -> String {
        let endpoint = std::env::var("HF_ENDPOINT")
            .ok()
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "https://huggingface.co".to_string());
        format!(
            "{}/{}/resolve/{}/{}",
            endpoint, self.repo, self.revision, file.path
        )
    }

    pub fn required_ids(&self) -> Vec<String> {
        self.components
            .iter()
            .filter(|c| c.required)
            .map(|c| c.id.clone())
            .collect()
    }
}

/* ---------------------------------------------------------------- */
/* Status                                                            */
/* ---------------------------------------------------------------- */

#[derive(Debug, Clone, Serialize)]
pub struct ComponentStatus {
    pub id: String,
    pub label: String,
    pub required: bool,
    pub size_bytes: u64,
    pub present_bytes: u64,
    pub files_done: usize,
    pub files_total: usize,
    pub ready: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct StatusReport {
    pub root: String,
    pub total_bytes: u64,
    pub present_bytes: u64,
    /// True when every `required` component is complete.
    pub ready: bool,
    /// Whether a video engine binary is present. Without it the video weights
    /// are unusable, so the UI must not treat them as a blocking download.
    pub engine_available: bool,
    /// The desktop host may provision only its managed cache, never a selected custom root.
    pub can_download: bool,
    pub components: Vec<ComponentStatus>,
}

fn file_complete(root: &Path, file: &FileEntry) -> bool {
    match std::fs::metadata(root.join(&file.path)) {
        Ok(meta) => meta.is_file() && meta.len() == file.size,
        Err(_) => false,
    }
}

pub fn status(manifest: &Manifest, root: &Path) -> StatusReport {
    let mut components = Vec::with_capacity(manifest.components.len());
    let mut present_total = 0u64;
    let mut ready = true;

    for c in &manifest.components {
        let mut present = 0u64;
        let mut done = 0usize;
        for f in &c.files {
            if file_complete(root, f) {
                present += f.size;
                done += 1;
            }
        }
        let mocked = mock_big_cache() && c.size_bytes >= MOCK_BIG_THRESHOLD;
        if c.required && done < c.files.len() && !mocked {
            ready = false;
        }
        present_total += present;
        components.push(ComponentStatus {
            id: c.id.clone(),
            label: c.label.clone(),
            required: c.required,
            size_bytes: c.size_bytes,
            present_bytes: present,
            files_done: done,
            files_total: c.files.len(),
            ready: mocked || (done == c.files.len() && !c.files.is_empty()),
        });
    }

    StatusReport {
        root: root.to_string_lossy().to_string(),
        total_bytes: manifest.total_bytes,
        present_bytes: present_total,
        ready,
        engine_available: false,
        can_download: false,
        components,
    }
}

/* ---------------------------------------------------------------- */
/* Download                                                          */
/* ---------------------------------------------------------------- */

#[derive(Debug, Clone, Serialize)]
pub struct Progress {
    pub component_id: String,
    pub file: String,
    pub file_index: usize,
    pub file_total: usize,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub bytes_per_second: f64,
    /// download | verify | done | cancelled | error
    pub phase: String,
    pub message: Option<String>,
}

fn partial_path(dst: &Path) -> PathBuf {
    let name = dst
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "download".to_string());
    dst.with_file_name(format!("{name}.partial"))
}

async fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file = tokio::fs::File::open(path)
        .await
        .map_err(|e| format!("open for verify: {e}"))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = tokio::io::AsyncReadExt::read(&mut file, &mut buf)
            .await
            .map_err(|e| format!("read for verify: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// Downloads the given components into `root`.
///
/// Files are written to `<name>.partial`, resumed with a Range request when a
/// partial file already exists, verified against the manifest SHA-256, then
/// renamed into place. Completed files are skipped on re-run.
pub async fn download<F>(
    client: &reqwest::Client,
    manifest: &Manifest,
    component_ids: &[String],
    root: &Path,
    cancel: Arc<AtomicBool>,
    on_progress: F,
) -> Result<(), String>
where
    F: FnMut(Progress),
{
    download_with(
        client,
        manifest,
        component_ids,
        root,
        cancel,
        &DownloadOptions::default(),
        on_progress,
    )
    .await
}

pub async fn download_with<F>(
    client: &reqwest::Client,
    manifest: &Manifest,
    component_ids: &[String],
    root: &Path,
    cancel: Arc<AtomicBool>,
    options: &DownloadOptions,
    mut on_progress: F,
) -> Result<(), String>
where
    F: FnMut(Progress),
{
    std::fs::create_dir_all(root).map_err(|e| format!("create {}: {e}", root.display()))?;

    let mut files: Vec<(String, FileEntry)> = Vec::new();
    for id in component_ids {
        let c = manifest
            .component(id)
            .ok_or_else(|| format!("unknown component: {id}"))?;
        let mocked = mock_big_cache() && c.size_bytes >= MOCK_BIG_THRESHOLD;
        for f in &c.files {
            if mocked {
                continue;
            }
            if options.should_refetch(f) || !file_complete(root, f) {
                files.push((c.id.clone(), f.clone()));
            }
        }
    }

    let total_bytes: u64 = files.iter().map(|(_, f)| f.size).sum();
    let mut downloaded_total = 0u64;
    let file_total = files.len();

    for (index, (component_id, file)) in files.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            on_progress(Progress {
                component_id: component_id.clone(),
                file: file.path.clone(),
                file_index: index,
                file_total,
                downloaded_bytes: downloaded_total,
                total_bytes,
                bytes_per_second: 0.0,
                phase: "cancelled".into(),
                message: None,
            });
            return Err("cancelled".into());
        }

        let dst = root.join(&file.path);
        if let Some(parent) = dst.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
        let part = partial_path(&dst);

        // Announce the file before the first byte arrives: a stalled connection
        // would otherwise leave the UI without any progress at all.
        on_progress(Progress {
            component_id: component_id.clone(),
            file: file.path.clone(),
            file_index: index,
            file_total,
            downloaded_bytes: downloaded_total,
            total_bytes,
            bytes_per_second: 0.0,
            phase: "download".into(),
            message: Some("connecting".into()),
        });

        if options.should_refetch(file) {
            let _ = tokio::fs::remove_file(&dst).await;
            let _ = tokio::fs::remove_file(&part).await;
        }

        let mut attempt = 0;
        let max_attempts = 30;
        loop {
            attempt += 1;
            let have = tokio::fs::metadata(&part).await.map(|m| m.len()).unwrap_or(0);
            let mut offset = downloaded_total + have;
            let mut req = client.get(manifest.file_url(file));
            if have > 0 {
                req = req.header(reqwest::header::RANGE, format!("bytes={have}-"));
            }
            let resp = match tokio::time::timeout(RESPONSE_HEADER_TIMEOUT, req.send()).await {
                Err(_) => {
                    if attempt >= max_attempts {
                        return Err(format!("timeout waiting for headers: {}", file.path));
                    }
                    continue;
                }
                Ok(Err(e)) => {
                    if attempt >= max_attempts {
                        return Err(format!("GET {}: {e}", file.path));
                    }
                    on_progress(Progress {
                        component_id: component_id.clone(),
                        file: file.path.clone(),
                        file_index: index,
                        file_total,
                        downloaded_bytes: downloaded_total + have,
                        total_bytes,
                        bytes_per_second: 0.0,
                        phase: "download".into(),
                        message: Some(format!("retry {attempt}")),
                    });
                    tokio::time::sleep(std::time::Duration::from_secs(1)).await;
                    continue;
                }
                Ok(Ok(r)) => r,
            };
            let resp = match resp.error_for_status() {
                Ok(r) => r,
                Err(e) => {
                    if attempt >= max_attempts {
                        return Err(format!("HTTP {}: {e}", file.path));
                    }
                    tokio::time::sleep(std::time::Duration::from_secs(1)).await;
                    continue;
                }
            };

            let mut out = tokio::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&part)
                .await
                .map_err(|e| format!("open {}: {e}", part.display()))?;

            let mut stream_error: Option<String> = None;
            let mut stream = resp.bytes_stream();
            let started = std::time::Instant::now();
            let mut last_emit = std::time::Instant::now();
            let mut window_bytes = 0u64;

            loop {
                if cancel.load(Ordering::Relaxed) {
                    out.flush().await.ok();
                    return Err("cancelled".into());
                }
                // A stalled connection looks identical to a slow one from the
                // socket's point of view, so bound the wait for the next chunk
                // and resume with a Range request when it trips.
                let next = tokio::time::timeout(STREAM_IDLE_TIMEOUT, stream.next()).await;
                let chunk = match next {
                    Err(_) => {
                        stream_error = Some(format!("stalled: {}", file.path));
                        break;
                    }
                    Ok(None) => break,
                    Ok(Some(Ok(c))) => c,
                    Ok(Some(Err(e))) => {
                        stream_error = Some(format!("stream {}: {e}", file.path));
                        break;
                    }
                };
                out.write_all(&chunk)
                    .await
                    .map_err(|e| format!("write {}: {e}", part.display()))?;
                offset += chunk.len() as u64;
                window_bytes += chunk.len() as u64;
                let elapsed = last_emit.elapsed().as_secs_f64();
                if elapsed >= 0.25 {
                    // tokio's File buffers writes; flush so partial progress is
                    // visible on disk and survives an interrupted run.
                    out.flush().await.ok();
                    on_progress(Progress {
                        component_id: component_id.clone(),
                        file: file.path.clone(),
                        file_index: index,
                        file_total,
                        downloaded_bytes: offset,
                        total_bytes,
                        bytes_per_second: window_bytes as f64 / elapsed,
                        phase: "download".into(),
                        message: None,
                    });
                    last_emit = std::time::Instant::now();
                    window_bytes = 0;
                }
            }
            out.flush().await.ok();
            drop(out);

            if let Some(err) = stream_error {
                if attempt >= max_attempts {
                    return Err(err);
                }
                continue;
            }

            let size = tokio::fs::metadata(&part).await.map(|m| m.len()).unwrap_or(0);
            on_progress(Progress {
                component_id: component_id.clone(),
                file: file.path.clone(),
                file_index: index,
                file_total,
                downloaded_bytes: offset,
                total_bytes,
                bytes_per_second: if started.elapsed().as_secs_f64() > 0.0 {
                    (size as f64) / started.elapsed().as_secs_f64()
                } else {
                    0.0
                },
                phase: "verify".into(),
                message: None,
            });

            if size != file.size {
                let _ = tokio::fs::remove_file(&part).await;
                if attempt >= max_attempts {
                    return Err(format!(
                        "{}: expected {} bytes, got {size}",
                        file.path, file.size
                    ));
                }
                continue;
            }

            let digest = sha256_file(&part).await?;
            if !digest.eq_ignore_ascii_case(&file.sha256) {
                let _ = tokio::fs::remove_file(&part).await;
                if attempt >= max_attempts {
                    return Err(format!("{}: sha256 mismatch", file.path));
                }
                continue;
            }

            tokio::fs::rename(&part, &dst)
                .await
                .map_err(|e| format!("rename {}: {e}", dst.display()))?;
            downloaded_total += file.size;
            on_progress(Progress {
                component_id: component_id.clone(),
                file: file.path.clone(),
                file_index: index,
                file_total,
                downloaded_bytes: downloaded_total,
                total_bytes,
                bytes_per_second: 0.0,
                phase: "done".into(),
                message: None,
            });
            break;
        }
    }

    Ok(())
}

/// Files below this size are always re-fetched during provisioning so the
/// download / verify / rename path is exercised on every run. Larger files are
/// treated as cacheable — re-downloading 39 GB on each iteration is pointless.
pub const SMALL_FILE_BYTES: u64 = 8 * 1024 * 1024;

/// Bring-up switch: when `LOCAVATAR_MOCK_BIG_CACHE=1`, components at or above
/// `MOCK_BIG_THRESHOLD` are reported as present without touching the network.
/// Only the small files are then really fetched, which keeps the download /
/// verify / rename path exercised without moving tens of gigabytes.
pub const MOCK_BIG_THRESHOLD: u64 = 1 << 30;

pub fn mock_big_cache() -> bool {
    option_env!("LOCAVATAR_NVIDIA_RELEASE").is_none()
        && matches!(std::env::var("LOCAVATAR_MOCK_BIG_CACHE").as_deref(), Ok("1"))
}

/// Abort a transfer when no chunk arrives for this long; the partial file is
/// kept and the next attempt resumes with a Range request.
pub const STREAM_IDLE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Upper bound for receiving response headers; a proxy can accept the TCP
/// connection and then never answer, which would otherwise hang forever.
pub const RESPONSE_HEADER_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

#[derive(Debug, Clone)]
pub struct DownloadOptions {
    /// Re-download files below `small_file_bytes` even when present.
    pub force_small_redownload: bool,
    pub small_file_bytes: u64,
}

impl Default for DownloadOptions {
    fn default() -> Self {
        Self {
            force_small_redownload: true,
            small_file_bytes: SMALL_FILE_BYTES,
        }
    }
}

impl DownloadOptions {
    fn should_refetch(&self, file: &FileEntry) -> bool {
        self.force_small_redownload && file.size < self.small_file_bytes
    }
}

/// Imports a pre-existing model tree (e.g. copied from another machine) into
/// `root`. Files already present with the expected size are left alone; new
/// files are hard-linked when possible and copied otherwise.
pub fn seed_from(src: &Path, root: &Path) -> Result<usize, String> {
    if !src.is_dir() {
        return Err(format!("seed dir not found: {}", src.display()));
    }
    let mut linked = 0usize;
    let mut stack = vec![src.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).map_err(|e| format!("read {}: {e}", dir.display()))? {
            let entry = entry.map_err(|e| e.to_string())?;
            let path = entry.path();
            let meta = entry.metadata().map_err(|e| e.to_string())?;
            if meta.is_dir() {
                stack.push(path);
                continue;
            }
            if !meta.is_file() {
                continue;
            }
            let rel = path.strip_prefix(src).map_err(|e| e.to_string())?;
            let dst = root.join(rel);
            if let Some(parent) = dst.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            if dst.is_file() && std::fs::metadata(&dst).map(|m| m.len()).unwrap_or(0) == meta.len() {
                continue;
            }
            if std::fs::hard_link(&path, &dst).is_err() {
                std::fs::copy(&path, &dst).map_err(|e| format!("copy {}: {e}", path.display()))?;
            }
            linked += 1;
        }
    }
    Ok(linked)
}

/// Removes only the files (and `.partial` scratch files) listed for `component_id`
/// inside `root`. Empty subdirectories inside `root` are pruned afterward.
pub fn delete_component(manifest: &Manifest, component_id: &str, root: &Path) -> Result<usize, String> {
    let component = manifest
        .component(component_id)
        .ok_or_else(|| format!("unknown component: {component_id}"))?;
    let mut removed = 0usize;
    for f in &component.files {
        let rel = Path::new(&f.path);
        if rel.is_absolute()
            || rel
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir | std::path::Component::RootDir | std::path::Component::Prefix(_)))
        {
            return Err(format!("unsafe manifest path: {}", f.path));
        }
        let dst = root.join(rel);
        for candidate in [dst.clone(), partial_path(&dst)] {
            if candidate.is_file() {
                std::fs::remove_file(&candidate)
                    .map_err(|e| format!("remove {}: {e}", candidate.display()))?;
                removed += 1;
            }
        }
        let mut cur = dst.parent();
        while let Some(dir) = cur {
            if dir == root {
                break;
            }
            if std::fs::remove_dir(dir).is_err() {
                break;
            }
            cur = dir.parent();
        }
    }
    Ok(removed)
}

/// Returns true when `h3_root` holds the minimum Realita H3 weights required by
/// `h3_bundle.py` / `h3_stream_daemon` / `h3_live_worker` (any supported DiT variant,
/// Qwen3-VL text encoder, tokenizer, and condition/video VAE).
pub fn h3_core_ready(h3_root: &Path) -> bool {
    let has_dit = [
        "diffusion_models/minimax_h3_sensenova_realita_v1_mlx_int4.safetensors",
        "diffusion_models/minimax_h3_sensenova_realita_v1_mlx_int8.safetensors",
        "diffusion_models/minimax_h3_sensenova_realita_v1_pruned_nvfp4_convrot.safetensors",
        "diffusion_models/minimax_h3_sensenova_realita_v1_pruned_svdquant_nvfp4.safetensors",
        "diffusion_models/minimax_h3_sensenova_realita_v1_pruned_int8_convrot.safetensors",
    ]
    .iter()
    .any(|rel| h3_root.join(rel).is_file());
    let has_te = [
        "text_encoders/qwen3vl_32b_minimax_h3_mlx_int4.safetensors",
        "text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors",
        "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_convrot.safetensors",
        "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
    ]
    .iter()
    .any(|rel| h3_root.join(rel).is_file());
    let has_tok = h3_root.join("tokenizer/tokenizer.json").is_file();
    let has_cond_vae = h3_root.join("vae/minimax_h3_video_vae_fp16.safetensors").is_file();
    has_dit && has_te && has_tok && has_cond_vae
}

/// Returns true when `s3_root` holds a complete macOS MLX Vidu-S3 weight suite
/// (folded Q4/Q8 backbone + refiner + T5Gemma Q4 + Wan2.2 encoder + LightVAE + Audio VAE + Wav2Vec2).
pub fn vidu_s3_mlx_core_ready(s3_root: &Path) -> bool {
    let has_bb = [
        "avatar-mini/backbone/mlx_int4_g64_folded/model.safetensors",
        "avatar-mini/backbone/mlx_int8_g64_folded/model.safetensors",
        "avatar-mini/backbone/mlx_int8_g64/model.safetensors.index.json",
    ]
    .iter()
    .any(|rel| s3_root.join(rel).is_file());
    let has_rf = [
        "refiner/avatar/mlx_int4_g64_folded/model.safetensors",
        "refiner/avatar/mlx_int8_g64_folded/model.safetensors",
        "refiner/avatar/quantized/config.json",
    ]
    .iter()
    .any(|rel| s3_root.join(rel).is_file());
    let has_te = [
        "local/t5gemma-9b-9b-prefixlm-it-encoder-mlx-int4-g64/config.json",
        "text_encoders/t5gemma-9b-9b-prefixlm-it-encoder-mlx-int4-g64/config.json",
    ]
    .iter()
    .any(|rel| s3_root.join(rel).is_file());
    let has_enc = [
        "local/video_vae/vidu_s3_wan22_encoder_bf16.safetensors",
        "vae/vidu_s3_wan22_encoder_bf16.safetensors",
    ]
    .iter()
    .any(|rel| s3_root.join(rel).is_file());
    let has_dec = s3_root.join("lightvae/decoder.safetensors").is_file()
        || s3_root.join("vae/vidu_s3_lightvae_decoder_pruned.safetensors").is_file();
    let has_dac = s3_root.join("audio_vae/model.safetensors").is_file()
        || s3_root.join("vae/vidu_s3_avatar_dac_fp32.safetensors").is_file();
    let has_w2v = s3_root.join("local/wav2vec/model.safetensors").is_file()
        || s3_root.join("audio_encoders/vidu_s3_wav2vec2_base_960h/vidu_s3_wav2vec2_base_960h.safetensors").is_file();
    has_bb && has_rf && has_te && has_enc && has_dec && has_dac && has_w2v
}

/// Returns true when `wearact_root` holds the 3 required WearAct-480p (MLX Q4/Q8 or FP8) + Wan2.2 VAE files.
pub fn wearact_core_ready(wearact_root: &Path) -> bool {
    let has_dit = [
        "wearact-480p-mlx-int4-g64.safetensors",
        "wearact-480p-mlx-int8-g64.safetensors",
        "wearact-480p-fp8-e4m3.safetensors",
    ]
    .iter()
    .any(|rel| wearact_root.join(rel).is_file());
    has_dit
        && wearact_root.join("wan22_vae_encoder_bf16.safetensors").is_file()
        && wearact_root.join("lightvae_wan22_64ch_decoder.safetensors").is_file()
}

/// Returns true when `loxi_root` holds the required Loxi-Edit (MLX Q8/Q4 or FP8) DiTs + Wan2.1 VAE files.
pub fn loxi_core_ready(loxi_root: &Path) -> bool {
    let has_high = [
        "loxi_high_mlx_int8_g64.safetensors",
        "loxi_high_mlx_int4_g64.safetensors",
        "loxi_high_fp8_e4m3.safetensors",
    ]
    .iter()
    .any(|rel| loxi_root.join(rel).is_file());
    let has_low = [
        "loxi_low_mlx_int8_g64.safetensors",
        "loxi_low_mlx_int4_g64.safetensors",
        "loxi_low_fp8_e4m3.safetensors",
    ]
    .iter()
    .any(|rel| loxi_root.join(rel).is_file());
    let has_vae = loxi_root.join("wan21_vae_bf16.safetensors").is_file()
        || loxi_root.join("lightvaew2_1_bf16.safetensors").is_file();
    has_high && has_low && has_vae
}

pub fn http_client() -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .user_agent("LocAvatar/0.1 (+https://github.com/locraftapp/locavatar)")
        .connect_timeout(std::time::Duration::from_secs(20))
        // The HF CDN stalls on HTTP/2 when tunnelled through some proxies;
        // HTTP/1.1 has been reliable for range requests and large bodies.
        .http1_only()
        .build()
        .map_err(|e| e.to_string())
}

/* ---------------------------------------------------------------- */
/* Tests — run with: cargo test --release -- --nocapture            */
/* ---------------------------------------------------------------- */

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest() -> Manifest {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("resources")
            .join(MANIFEST_FILE);
        Manifest::load(&path).expect("manifest loads")
    }

    #[test]
    fn h3_manifest_is_valid_and_pinned() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("resources")
            .join(H3_MANIFEST_FILE);
        let m = Manifest::load(&path).expect("h3 manifest loads");
        assert_eq!(m.schema, 1);
        assert_eq!(m.repo, "locraftapp/h3-realtime");
        assert_eq!(m.revision.len(), 40);
        assert!(m.revision.chars().all(|c| c.is_ascii_hexdigit()));
        assert!(m.components.iter().any(|c| c.id == "h3_dit_nvfp4"));
        assert!(m.components.iter().any(|c| c.id == "h3_text_encoder"));
        assert!(m.components.iter().any(|c| c.id == "h3_vae_core"));
        for c in &m.components {
            assert!(!c.files.is_empty());
            for f in &c.files {
                assert_eq!(f.sha256.len(), 64, "invalid sha256 for {}", f.path);
                assert!(f.sha256.chars().all(|ch| ch.is_ascii_hexdigit()));
                assert!(f.size > 0);
            }
        }
    }

    #[test]
    fn wearact_and_loxi_manifests_are_valid() {
        for (file, expected_repo) in [
            (WEARACT_MANIFEST_FILE, "locraftapp/wearact-480p-fp8"),
            (LOXI_MANIFEST_FILE, "locraftapp/loxi-edit-fp8"),
        ] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("resources")
                .join(file);
            let m = Manifest::load(&path).expect(file);
            assert_eq!(m.schema, 1);
            assert_eq!(m.repo, expected_repo);
            assert!(!m.components.is_empty());
            for c in &m.components {
                assert!(!c.files.is_empty());
                for f in &c.files {
                    assert_eq!(f.sha256.len(), 64, "invalid sha256 for {}", f.path);
                    assert!(f.sha256.chars().all(|ch| ch.is_ascii_hexdigit()));
                    assert!(f.size > 0);
                }
            }
        }
    }

    #[test]
    fn delete_component_removes_only_declared_files() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("resources")
            .join(H3_MANIFEST_FILE);
        let m = Manifest::load(&path).expect("h3 manifest loads");
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("locavatar-h3-del-{nonce}"));
        let target = root.join("vae/fast_h3_vae_noncausal_24l_bf16.safetensors");
        let keep = root.join("vae/keep-me.txt");
        std::fs::create_dir_all(target.parent().unwrap()).unwrap();
        std::fs::write(&target, b"dummy").unwrap();
        std::fs::write(&keep, b"stay").unwrap();

        let removed = delete_component(&m, "h3_vae_sol24", &root).unwrap();
        assert_eq!(removed, 1);
        assert!(!target.exists());
        assert!(keep.is_file());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn manifest_is_app_required_only() {
        let m = manifest();
        assert_eq!(m.schema, 1);
        assert!(m.components.iter().any(|c| c.id == "audio"));
        assert!(m.components.iter().any(|c| c.id == "core_video"));
        // nvfp4 is not referenced by the int4 index and must not ship.
        for c in &m.components {
            for f in &c.files {
                assert!(!f.path.contains("nvfp4"), "unexpected nvfp4 file: {}", f.path);
            }
        }
        assert!(m.total_bytes > 30_000_000_000, "expected ~39.6 GB");
    }

    /// Provisions the speech stack into the real `%APPDATA%\LocAvatar\models`
    /// directory so the desktop app can be exercised end-to-end.
    /// Run explicitly: cargo test --release provision_audio -- --ignored --nocapture
    #[tokio::test]
    #[ignore]
    async fn provision_audio_into_appdata() {
        let m = manifest();
        let root = std::env::var("LOCAVATAR_MODELS_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                PathBuf::from(std::env::var("APPDATA").expect("APPDATA"))
                    .join("LocAvatar")
                    .join("models")
            });
        eprintln!("target = {}", root.display());
        let client = http_client().expect("client");
        download(
            &client,
            &m,
            &["audio".to_string(), "docs".to_string()],
            &root,
            Arc::new(AtomicBool::new(false)),
            |p| {
                if p.phase == "done" {
                    eprintln!("[done {}/{}] {} ", p.file_index + 1, p.file_total, p.file);
                }
            },
        )
        .await
        .expect("provision audio");
        let report = status(&m, &root);
        let audio = report.components.iter().find(|c| c.id == "audio").unwrap();
        assert!(audio.ready, "audio not ready: {audio:?}");
        eprintln!("audio ready: {} files", audio.files_done);
    }

    #[tokio::test]
    async fn downloads_docs_component_and_verifies() {
        let m = manifest();
        let root = std::env::temp_dir().join("locavatar-test-models");
        let _ = std::fs::remove_dir_all(&root);
        let client = http_client().expect("client");
        let cancel = Arc::new(AtomicBool::new(false));
        let mut last = String::new();

        download(
            &client,
            &m,
            &["docs".to_string()],
            &root,
            cancel,
            |p| {
                if p.phase != last {
                    eprintln!("[{}] {} {} / {}", p.phase, p.file, p.downloaded_bytes, p.total_bytes);
                    last = p.phase.clone();
                }
            },
        )
        .await
        .expect("download docs");

        let report = status(&m, &root);
        let docs = report.components.iter().find(|c| c.id == "docs").unwrap();
        assert!(docs.ready, "docs not ready: {docs:?}");
        assert_eq!(docs.files_done, docs.files_total);

        // Second pass: every docs file is < 8 MB, so the policy must re-fetch
        // them even though they are already complete.
        let mut refetched = 0usize;
        let opts = DownloadOptions::default();
        assert!(opts.force_small_redownload);
        download_with(
            &client,
            &m,
            &["docs".to_string()],
            &root,
            Arc::new(AtomicBool::new(false)),
            &opts,
            |p| {
                if p.phase == "done" {
                    refetched += 1;
                }
            },
        )
        .await
        .expect("second pass");
        assert_eq!(refetched, 9, "small files should be re-fetched every run");
    }
}
