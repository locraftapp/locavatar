use serde::{Deserialize, Serialize};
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

pub struct NativeWorker {
    child: Child,
    stdin: Arc<Mutex<ChildStdin>>,
    stdout: BufReader<ChildStdout>,
    pub fps: u32,
    pub width: u32,
    pub height: u32,
}

impl NativeWorker {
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
        if scale > 1 && nanovsr.exists() {
            cmd.arg("--nanovsr")
                .arg(nanovsr)
                .arg("--upscale")
                .arg(scale.to_string());
        }

        for flag in gpu_flags {
            cmd.arg(flag);
        }

        cmd.arg("--prompt")
            .arg("Locked tripod portrait. Keep the face centered at a constant size and the background still. Relaxed posture, with very small head movements, natural blinks and subtle breathing.");

        cmd.env("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        #[cfg(target_os = "windows")]
        {
            cmd.creation_flags(0x08000000);
            let hip_root = std::env::var("HIP_PATH")
                .or_else(|_| std::env::var("HIP_PATH_62"))
                .unwrap_or_else(|_| r"C:\Program Files\AMD\ROCm\6.2".to_string());
            let hip_bin = Path::new(&hip_root).join("bin");
            if hip_bin.is_dir() {
                let current_path = std::env::var("PATH").unwrap_or_default();
                cmd.env("PATH", format!("{};{}", hip_bin.display(), current_path));
            }
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn vidu_generate worker: {}", e))?;
        let stdin = child.stdin.take().ok_or("Missing worker stdin")?;
        let stdout = child.stdout.take().ok_or("Missing worker stdout")?;
        if let Some(stderr) = child.stderr.take() {
            std::thread::spawn(move || {
                let reader = BufReader::new(stderr);
                for line in reader.lines().map_while(Result::ok) {
                    eprintln!("[vidu_worker] {}", line);
                }
            });
        }
        let mut reader = BufReader::new(stdout);

        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
            if n == 0 {
                return Err("vidu_generate worker exited before ready".to_string());
            }
            if let Ok(ev) = serde_json::from_str::<WorkerEvent>(line.trim()) {
                if ev.event == "ready" {
                    return Ok(Self {
                        child,
                        stdin: Arc::new(Mutex::new(stdin)),
                        stdout: reader,
                        fps: ev.fps.unwrap_or(24),
                        width: ev.width.unwrap_or(avatar_w * scale),
                        height: ev.height.unwrap_or(avatar_h * scale),
                    });
                } else if ev.event == "error" {
                    return Err(ev.message.unwrap_or_else(|| "Worker startup error".to_string()));
                }
            }
        }
    }

    pub fn cancel_handle(&self) -> Arc<Mutex<ChildStdin>> {
        self.stdin.clone()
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
            let mut guard = self.stdin.lock().map_err(|e| e.to_string())?;
            guard.write_all(payload.as_bytes()).map_err(|e| e.to_string())?;
            guard.flush().map_err(|e| e.to_string())?;
        }

        let mut line = String::new();
        loop {
            line.clear();
            let n = self.stdout.read_line(&mut line).map_err(|e| e.to_string())?;
            if n == 0 {
                return Err("vidu_generate worker closed stdout unexpectedly".to_string());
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
                        self.stdout.read_exact(&mut rgb).map_err(|e| e.to_string())?;
                    }
                    if pcm_bytes > 0 {
                        self.stdout.read_exact(&mut pcm).map_err(|e| e.to_string())?;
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

impl Drop for NativeWorker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
