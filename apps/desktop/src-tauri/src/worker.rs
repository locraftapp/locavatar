use crate::h3_native::NativeH3Session;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

pub struct VideoChunk {
    pub count: usize,
    pub rgb: Vec<u8>,
    pub pcm: Vec<u8>,
}

#[derive(Deserialize)]
struct WorkerEvent {
    event: String,
    fps: Option<u32>,
    width: Option<u32>,
    height: Option<u32>,
    count: Option<usize>,
    rgb_bytes: Option<usize>,
    pcm_bytes: Option<usize>,
    message: Option<String>,
}

#[derive(Serialize)]
struct RenderReq<'a> {
    id: u64,
    duration: f64,
    quiet: bool,
    seed: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    audio: Option<&'a str>,
}

struct ViduProcess {
    child: Child,
    stdin: Arc<Mutex<ChildStdin>>,
    stdout: BufReader<ChildStdout>,
    diagnostics: Arc<Mutex<VecDeque<u8>>>,
}

impl Drop for ViduProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

enum WorkerBackend {
    Vidu(ViduProcess),
    H3Native(NativeH3Session),
}

pub struct NativeWorker {
    backend: WorkerBackend,
    pub fps: u32,
    pub width: u32,
    pub height: u32,
}

impl NativeWorker {
    fn is_unified_swift_mlx(bin: &Path) -> bool {
        bin.file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n == "locavatar-mlx")
    }

    pub fn spawn(
        engine_path: &Path,
        model_root: &Path,
        image_path: &Path,
        work_dir: &Path,
        avatar_w: u32,
        avatar_h: u32,
        scale: u32,
        gpu_flags: &[String],
    ) -> Result<Self, String> {
        let mut cmd = Command::new(engine_path);
        if Self::is_unified_swift_mlx(engine_path) {
            cmd.arg("vidu_generate");
        }
        cmd.arg("--live-worker")
            .arg("--model-root")
            .arg(model_root)
            .arg("--image")
            .arg(image_path)
            .arg("--avatar-size")
            .arg(avatar_w.to_string())
            .arg(avatar_h.to_string())
            .arg("--output")
            .arg(work_dir);

        let nanovsr = model_root.join("upscale_models").join("nanovsr_644k_x4.safetensors");
        if scale > 1 {
            if !nanovsr.is_file() {
                return Err("Requested NanoVSR weight is missing".into());
            }
            cmd.arg("--nanovsr")
                .arg(nanovsr)
                .arg("--upscale")
                .arg(scale.to_string());
        } else {
            #[cfg(target_os = "macos")]
            cmd.arg("--upscale").arg("1");
        }

        #[cfg(target_os = "macos")]
        cmd.arg("--prefer-q4");

        for flag in gpu_flags {
            cmd.arg(flag);
        }

        cmd.arg("--prompt")
            .arg("Locked tripod portrait. Keep the face centered at a constant size and the background still. Relaxed posture, with very small head movements, natural blinks and subtle breathing.");

        cmd.env("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True");
        if let Some(engine_dir) = engine_path.parent() {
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
            let tensile_dir = engine_dir.join("rocblas").join("library");
            if tensile_dir.is_dir() {
                cmd.env("ROCBLAS_TENSILE_LIBPATH", tensile_dir);
            }
        }
        Self::spawn_command(cmd, avatar_w * scale, avatar_h * scale, "vidu_generate")
    }

    pub fn spawn_h3_mlx(
        worker_bin: &Path,
        h3_model_root: &Path,
        shared_model_root: &Path,
        image_path: &Path,
        work_dir: &Path,
        avatar_w: u32,
        avatar_h: u32,
        scale: u32,
    ) -> Result<Self, String> {
        let mut cmd = Command::new(worker_bin);
        if Self::is_unified_swift_mlx(worker_bin) {
            cmd.arg("h3_live_worker");
        }
        cmd.arg("--live-worker")
            .arg("--model-root")
            .arg(h3_model_root)
            .arg("--image")
            .arg(image_path)
            .arg("--avatar-size")
            .arg(avatar_w.to_string())
            .arg(avatar_h.to_string())
            .arg("--output")
            .arg(work_dir);

        if scale > 1 {
            let nanovsr_h3 = h3_model_root
                .join("upscale_models")
                .join("nanovsr_644k_x4.safetensors");
            let nanovsr_shared = shared_model_root
                .join("upscale_models")
                .join("nanovsr_644k_x4.safetensors");
            let nanovsr = if nanovsr_h3.is_file() {
                nanovsr_h3
            } else if nanovsr_shared.is_file() {
                nanovsr_shared
            } else {
                return Err("Requested NanoVSR weight is missing".into());
            };
            cmd.arg("--nanovsr")
                .arg(nanovsr)
                .arg("--upscale")
                .arg(scale.to_string());
        } else {
            cmd.arg("--upscale").arg("1");
        }

        if let Some(engine_dir) = worker_bin.parent() {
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

        Self::spawn_command(cmd, avatar_w * scale.max(1), avatar_h * scale.max(1), "h3_live_worker")
    }

    pub fn spawn_h3_native(
        daemon_bin: &Path,
        h3_model_root: &Path,
        image_path: &Path,
        work_dir: &Path,
        avatar_w: u32,
        avatar_h: u32,
        scale: u32,
    ) -> Result<Self, String> {
        let session = NativeH3Session::spawn(
            daemon_bin,
            h3_model_root,
            image_path,
            work_dir,
            avatar_w,
            avatar_h,
            scale,
        )?;
        let s = scale.max(1);
        Ok(Self {
            backend: WorkerBackend::H3Native(session),
            fps: 24,
            width: avatar_w * s,
            height: avatar_h * s,
        })
    }

    #[allow(dead_code)]
    pub fn spawn_h3(
        python_bin: &Path,
        worker_script: &Path,
        daemon_bin: &Path,
        h3_model_root: &Path,
        shared_model_root: &Path,
        image_path: &Path,
        work_dir: &Path,
        avatar_w: u32,
        avatar_h: u32,
        scale: u32,
    ) -> Result<Self, String> {
        let ws_low = worker_script.to_string_lossy().to_ascii_lowercase();
        let db_low = daemon_bin.to_string_lossy().to_ascii_lowercase();
        let is_amd_h3 = ws_low.contains("engines\\amd\\h3")
            || ws_low.contains("engines/amd/h3")
            || ws_low.contains("win-amd")
            || db_low.contains("windows-amd")
            || db_low.contains("win-amd");
        let (h3_variant, h3_vae, h3_attn) = if is_amd_h3 {
            ("nvfp4-base", "fast8", "flash-bf16")
        } else {
            ("nvfp4-auto", "auto", "sage-int8")
        };

        let mut cmd = Command::new(python_bin);
        #[cfg(target_os = "windows")]
        if Path::new(r"C:\ffmpeg\bin\ffmpeg.exe").is_file() {
            let cur_path = std::env::var("PATH").unwrap_or_default();
            if !cur_path.to_ascii_lowercase().contains(r"c:\ffmpeg\bin") {
                cmd.env("PATH", format!(r"C:\ffmpeg\bin;{cur_path}"));
            }
            cmd.env("FFMPEG_PATH", r"C:\ffmpeg\bin\ffmpeg.exe");
        }
        cmd.arg("-u")
            .arg(worker_script)
            .arg("--live-worker")
            .arg("--daemon-bin")
            .arg(daemon_bin)
            .arg("--model-root")
            .arg(h3_model_root)
            .arg("--image")
            .arg(image_path)
            .arg("--avatar-size")
            .arg(avatar_w.to_string())
            .arg(avatar_h.to_string())
            .arg("--h3-variant")
            .arg(h3_variant)
            .arg("--h3-vae")
            .arg(h3_vae)
            .arg("--h3-attention")
            .arg(h3_attn)
            .arg("--output")
            .arg(work_dir);

        if scale > 1 {
            let nanovsr_h3 = h3_model_root.join("upscale_models").join("nanovsr_644k_x4.safetensors");
            let nanovsr_shared = shared_model_root.join("upscale_models").join("nanovsr_644k_x4.safetensors");
            let nanovsr = if nanovsr_h3.is_file() {
                nanovsr_h3
            } else if nanovsr_shared.is_file() {
                nanovsr_shared
            } else {
                return Err("Requested NanoVSR weight is missing".into());
            };
            cmd.arg("--nanovsr")
                .arg(nanovsr)
                .arg("--upscale")
                .arg(scale.to_string());
        }

        Self::spawn_command(cmd, avatar_w * scale, avatar_h * scale, "h3_live_worker")
    }

    fn spawn_command(
        mut cmd: Command,
        expected_w: u32,
        expected_h: u32,
        label: &str,
    ) -> Result<Self, String> {
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        #[cfg(target_os = "windows")]
        cmd.creation_flags(0x08000000);

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn {label} worker: {e}"))?;
        // Continuously drain native diagnostics. A long-running worker can
        // otherwise fill its stderr pipe and silently deadlock mid-response.
        let diagnostics = Arc::new(Mutex::new(VecDeque::with_capacity(4096)));
        if let Some(mut stderr) = child.stderr.take() {
            let tail = diagnostics.clone();
            std::thread::spawn(move || {
                let mut buffer = [0u8; 1024];
                while let Ok(size) = stderr.read(&mut buffer) {
                    if size == 0 { break; }
                    if let Ok(mut bytes) = tail.lock() {
                        let discard = (bytes.len() + size).saturating_sub(4096);
                        bytes.drain(..discard);
                        bytes.extend(&buffer[..size]);
                    }
                }
            });
        }
        let ready = (|| -> Result<_, String> {
            let stdin = child.stdin.take().ok_or("Missing worker stdin")?;
            let stdout = child.stdout.take().ok_or("Missing worker stdout")?;
            let mut reader = BufReader::new(stdout);
            let mut line = String::new();
            loop {
                line.clear();
                let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
                if n == 0 {
                    return Err(format!("{label} worker exited before ready"));
                }
                if let Ok(ev) = serde_json::from_str::<WorkerEvent>(line.trim()) {
                    if ev.event == "ready" {
                        if (ev.width, ev.height, ev.fps) != (Some(expected_w), Some(expected_h), Some(24)) {
                            return Err(format!(
                                "Unexpected worker output: {:?}x{:?} at {:?} fps, expected {}x{} at 24 fps",
                                ev.width, ev.height, ev.fps, expected_w, expected_h
                            ));
                        }
                        return Ok((stdin, reader));
                    }
                    if ev.event == "error" {
                        return Err(ev.message.unwrap_or_else(|| "Worker startup error".to_string()));
                    }
                }
            }
        })();
        let (stdin, reader) = match ready {
            Ok(value) => value,
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("{error}{}", Self::diagnostic_suffix(&diagnostics)));
            }
        };
        Ok(Self {
            backend: WorkerBackend::Vidu(ViduProcess {
                child,
                stdin: Arc::new(Mutex::new(stdin)),
                stdout: reader,
                diagnostics,
            }),
            fps: 24,
            width: expected_w,
            height: expected_h,
        })
    }

    fn diagnostic_suffix(tail: &Mutex<VecDeque<u8>>) -> String {
        let Ok(bytes) = tail.lock() else { return String::new(); };
        let data: Vec<u8> = bytes.iter().copied().collect();
        if data.is_empty() { String::new() }
        else { format!(": {}", String::from_utf8_lossy(&data).trim()) }
    }

    pub fn is_alive(&mut self) -> bool {
        match &mut self.backend {
            WorkerBackend::Vidu(p) => matches!(p.child.try_wait(), Ok(None)),
            WorkerBackend::H3Native(h) => h.is_alive(),
        }
    }

    pub fn cancel_handle(&self) -> Arc<Mutex<ChildStdin>> {
        match &self.backend {
            WorkerBackend::Vidu(p) => p.stdin.clone(),
            WorkerBackend::H3Native(h) => h.cancel_handle(),
        }
    }

    pub fn send_cancel(stdin: &Arc<Mutex<ChildStdin>>, id: u64) {
        if let Ok(mut guard) = stdin.lock() {
            let msg = format!("{{\"cancel\":{}}}\n", id);
            let _ = guard.write_all(msg.as_bytes());
            let _ = guard.flush();
        }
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
        let proc = match &mut self.backend {
            WorkerBackend::H3Native(h) => {
                return h.render_stream(id, duration, quiet, seed, audio_path, on_chunk);
            }
            WorkerBackend::Vidu(p) => p,
        };
        let req = RenderReq {
            id,
            duration,
            quiet,
            seed,
            audio: audio_path,
        };
        let mut payload = serde_json::to_string(&req).map_err(|e| e.to_string())?;
        payload.push('\n');

        {
            let mut guard = proc.stdin.lock().map_err(|e| e.to_string())?;
            guard.write_all(payload.as_bytes()).map_err(|e| e.to_string())?;
            guard.flush().map_err(|e| e.to_string())?;
        }

        let mut line = String::new();
        loop {
            line.clear();
            let n = proc.stdout.read_line(&mut line).map_err(|e| e.to_string())?;
            if n == 0 {
                return Err(format!("vidu_generate worker closed stdout unexpectedly{}", Self::diagnostic_suffix(&proc.diagnostics)));
            }
            let ev: WorkerEvent = match serde_json::from_str(line.trim()) {
                Ok(v) => v,
                Err(_) => continue,
            };

            match ev.event.as_str() {
                "frames" => {
                    let count = ev.count.unwrap_or(0);
                    let rgb_bytes = ev.rgb_bytes.unwrap_or(0);
                    let pcm_bytes = ev.pcm_bytes.unwrap_or(0);
                    let mut rgb = vec![0u8; rgb_bytes];
                    let mut pcm = vec![0u8; pcm_bytes];
                    if rgb_bytes > 0 {
                        proc.stdout.read_exact(&mut rgb).map_err(|e| e.to_string())?;
                    }
                    if pcm_bytes > 0 {
                        proc.stdout.read_exact(&mut pcm).map_err(|e| e.to_string())?;
                    }
                    on_chunk(VideoChunk { count, rgb, pcm })?;
                }
                "done" => return Ok(false),
                "cancelled" => return Ok(true),
                "error" => {
                    return Err(ev.message.unwrap_or_else(|| "Worker render error".to_string()));
                }
                _ => {}
            }
        }
    }
}
