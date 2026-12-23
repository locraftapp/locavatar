use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

pub const SUPPORTED_AMD_ARCHES: &[&str] = &["gfx1100", "gfx1101", "gfx1102", "gfx1151"];

/// 15 GiB threshold (16 GB GPUs typically report ~15.8-16.0 GiB under Windows WDDM).
pub const RECOMMENDED_VRAM_BYTES: u64 = 15 * 1024 * 1024 * 1024;

#[derive(Debug, Clone, Deserialize)]
pub struct HipProbeDevice {
    #[serde(default)]
    pub index: i32,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub gcn_arch_name: String,
    #[serde(default)]
    pub total_global_mem: u64,
    #[serde(default)]
    pub multi_processor_count: i32,
    #[serde(default)]
    pub integrated: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct HipProbeOutput {
    #[serde(default)]
    pub ok: bool,
    #[serde(default)]
    pub driver_version: i32,
    #[serde(default)]
    pub runtime_version: i32,
    #[serde(default)]
    pub device_count: i32,
    #[serde(default)]
    pub error_code: i32,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub devices: Vec<HipProbeDevice>,
}

#[derive(Debug, Clone)]
pub struct HardwareProbeResult {
    pub gpu_summary: String,
    pub recommended_backend: String,
    pub gpu_vendor: String,
    pub gpu_arch: String,
    pub vram_total_bytes: u64,
    pub hip_runtime_ready: bool,
    pub hardware_status: String, // "supported" | "limited_vram" | "unsupported"
    pub hardware_warning_zh: Option<String>,
    pub hardware_warning_en: Option<String>,
    pub supported_arches: Vec<String>,
}

pub fn normalize_gcn_arch(raw: &str) -> String {
    raw.split(':')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
}

pub fn is_supported_amd_arch(arch: &str) -> bool {
    let norm = normalize_gcn_arch(arch);
    SUPPORTED_AMD_ARCHES.iter().any(|&a| a == norm)
}

fn format_gib(bytes: u64) -> String {
    let gib = bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    if gib >= 10.0 {
        format!("{:.0} GB", gib.round())
    } else {
        format!("{:.1} GB", gib)
    }
}

fn detect_vendor_from_name(name: &str) -> &'static str {
    let low = name.to_ascii_lowercase();
    if low.contains("amd") || low.contains("radeon") || low.contains("ati ") {
        "amd"
    } else if low.contains("nvidia") || low.contains("geforce") || low.contains("rtx") || low.contains("quadro") {
        "nvidia"
    } else if low.contains("intel") || low.contains("arc ") || low.contains("iris") || low.contains("uhd graphics") {
        "intel"
    } else {
        "unknown"
    }
}

fn supported_arches_vec() -> Vec<String> {
    SUPPORTED_AMD_ARCHES.iter().map(|s| (*s).to_string()).collect()
}

/// Pure classification function for Windows AMD ROCm builds so unit tests can
/// cover every supported, limited-VRAM, and unsupported hardware combination.
pub fn classify_amd_windows_hardware(
    hip_probe: Option<&HipProbeOutput>,
    fallback_gpu_name: Option<&str>,
    fallback_is_nvidia: bool,
) -> HardwareProbeResult {
    let supported_arches = supported_arches_vec();

    // Pick the best HIP device if the probe succeeded (prefer highest VRAM supported arch,
    // otherwise highest VRAM device).
    if let Some(probe) = hip_probe.filter(|p| p.ok && !p.devices.is_empty()) {
        let best = probe
            .devices
            .iter()
            .max_by_key(|d| {
                let arch_ok = u8::from(is_supported_amd_arch(&d.gcn_arch_name));
                (arch_ok, d.total_global_mem)
            })
            .unwrap();

        let arch = normalize_gcn_arch(&best.gcn_arch_name);
        let vram = best.total_global_mem;
        let gpu_name = if best.name.trim().is_empty() {
            "AMD Radeon GPU".to_string()
        } else {
            best.name.trim().to_string()
        };
        let gpu_summary = if !arch.is_empty() && vram > 0 {
            format!("{} · {} · {}", gpu_name, arch, format_gib(vram))
        } else if !arch.is_empty() {
            format!("{} · {}", gpu_name, arch)
        } else {
            gpu_name.clone()
        };

        if is_supported_amd_arch(&arch) {
            if vram > 0 && vram < RECOMMENDED_VRAM_BYTES {
                return HardwareProbeResult {
                    gpu_summary,
                    recommended_backend: format!("AMD ROCm / HIP ({arch})"),
                    gpu_vendor: "amd".to_string(),
                    gpu_arch: arch.clone(),
                    vram_total_bytes: vram,
                    hip_runtime_ready: true,
                    hardware_status: "limited_vram".to_string(),
                    hardware_warning_zh: Some(format!(
                        "检测到兼容的 AMD 显卡 {}（{}，可用显存 {}），但低于推荐的 16 GB：可流畅运行实时换人（Loxi-Edit，约 8 GB）与实时换装（WearAct，约 10 GB），运行 Vidu-S3 / Realita H3 数字人时可能出现显存不足。",
                        gpu_name,
                        arch,
                        format_gib(vram)
                    )),
                    hardware_warning_en: Some(format!(
                        "Compatible AMD GPU {} ({}, {} VRAM) detected, below the recommended 16 GB: Loxi-Edit (~8 GB) and WearAct (~10 GB) should run, while Vidu-S3 / Realita H3 may run out of VRAM.",
                        gpu_name,
                        arch,
                        format_gib(vram)
                    )),
                    supported_arches,
                };
            }

            return HardwareProbeResult {
                gpu_summary,
                recommended_backend: format!("AMD ROCm / HIP ({arch})"),
                gpu_vendor: "amd".to_string(),
                gpu_arch: arch,
                vram_total_bytes: vram,
                hip_runtime_ready: true,
                hardware_status: "supported".to_string(),
                hardware_warning_zh: None,
                hardware_warning_en: None,
                supported_arches,
            };
        }

        // AMD GPU detected via HIP, but architecture is not in RDNA 3 / 3.5 list.
        let (reason_zh, reason_en) = if arch.starts_with("gfx12") {
            (
                "当前安装包基于 ROCm 6.2（支持 RDNA 3 / 3.5：gfx1100/1101/1102/1151），暂不支持 RDNA 4（RX 9000 系列需 ROCm 6.4+ 版本）。",
                "This ROCm 6.2 package targets RDNA 3 / 3.5 (gfx1100/1101/1102/1151) and does not support RDNA 4 (RX 9000 series requires ROCm 6.4+).",
            )
        } else if arch.starts_with("gfx10") || arch.starts_with("gfx9") {
            (
                "当前显卡架构不支持 RDNA 3/3.5 硬件 WMMA 矩阵指令，推理内核无法在此架构上运行。",
                "This GPU architecture lacks RDNA 3/3.5 hardware WMMA matrix instructions required by the inference kernels.",
            )
        } else {
            (
                "当前显卡架构不在本安装包编译支持的架构列表（gfx1100 / gfx1101 / gfx1102 / gfx1151）中。",
                "This GPU architecture is not in the supported list (gfx1100 / gfx1101 / gfx1102 / gfx1151).",
            )
        };

        return HardwareProbeResult {
            gpu_summary,
            recommended_backend: format!("AMD ROCm / HIP ({} · Unsupported)", if arch.is_empty() { "unknown" } else { &arch }),
            gpu_vendor: "amd".to_string(),
            gpu_arch: arch.clone(),
            vram_total_bytes: vram,
            hip_runtime_ready: true,
            hardware_status: "unsupported".to_string(),
            hardware_warning_zh: Some(format!(
                "检测到 AMD 显卡 {}（{}）：{} 支持显卡：RX 7600–7900 XTX、Radeon PRO W7700–W7900、Ryzen AI Max（Radeon 8050S / 8060S）。",
                gpu_name,
                if arch.is_empty() { "未知架构" } else { &arch },
                reason_zh
            )),
            hardware_warning_en: Some(format!(
                "Detected AMD GPU {} ({}): {} Supported GPUs: RX 7600–7900 XTX, Radeon PRO W7700–W7900, Ryzen AI Max (Radeon 8050S / 8060S).",
                gpu_name,
                if arch.is_empty() { "unknown arch" } else { &arch },
                reason_en
            )),
            supported_arches,
        };
    }

    // HIP probe failed, returned 0 devices, or probe binary could not run.
    let raw_name = fallback_gpu_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Unknown GPU");
    let vendor = if fallback_is_nvidia {
        "nvidia"
    } else {
        detect_vendor_from_name(raw_name)
    };

    let probe_err = hip_probe
        .and_then(|p| p.error.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let (backend, warn_zh, warn_en) = match vendor {
        "nvidia" => (
            "NVIDIA GPU (Unsupported in AMD Edition)".to_string(),
            format!(
                "检测到 NVIDIA 显卡（{}）。当前安装的是 LocAvatar AMD ROCm 专版，无法在 NVIDIA 显卡上运行视频推理，请改用 NVIDIA CUDA 版本安装包。",
                raw_name
            ),
            format!(
                "Detected NVIDIA GPU ({}). This is the LocAvatar AMD ROCm edition and cannot run video inference on NVIDIA GPUs; please install the NVIDIA CUDA edition instead.",
                raw_name
            ),
        ),
        "intel" => (
            "Intel GPU (Unsupported in AMD Edition)".to_string(),
            format!(
                "检测到 Intel 显卡（{}）。当前 LocAvatar AMD ROCm 专版仅支持 AMD RDNA 3 / 3.5 显卡（RX 7600–7900 XTX、PRO W7700–W7900、Radeon 8050S / 8060S）。",
                raw_name
            ),
            format!(
                "Detected Intel GPU ({}). LocAvatar AMD ROCm edition only supports AMD RDNA 3 / 3.5 GPUs (RX 7600–7900 XTX, PRO W7700–W7900, Radeon 8050S / 8060S).",
                raw_name
            ),
        ),
        "amd" => {
            let err_suffix_zh = probe_err
                .map(|e| format!("（HIP 错误：{e}）"))
                .unwrap_or_default();
            let err_suffix_en = probe_err
                .map(|e| format!(" (HIP error: {e})"))
                .unwrap_or_default();
            (
                "AMD GPU (ROCm/HIP Not Ready)".to_string(),
                format!(
                    "检测到 AMD 显卡（{}），但 ROCm/HIP 运行时初始化失败{}。请确认显卡为 RDNA 3 / 3.5（RX 7000 系列或 Radeon 8050S / 8060S）并安装最新版 AMD Adrenalin 驱动。",
                    raw_name, err_suffix_zh
                ),
                format!(
                    "Detected AMD GPU ({}), but ROCm/HIP runtime initialization failed{}. Please ensure you have an RDNA 3 / 3.5 GPU (RX 7000 series or Radeon 8050S / 8060S) and update your AMD Adrenalin driver.",
                    raw_name, err_suffix_en
                ),
            )
        }
        _ => {
            let err_suffix_zh = probe_err
                .map(|e| format!("（HIP 检测：{e}）"))
                .unwrap_or_default();
            let err_suffix_en = probe_err
                .map(|e| format!(" (HIP probe: {e})"))
                .unwrap_or_default();
            (
                "No Compatible AMD GPU".to_string(),
                format!(
                    "未检测到兼容的 AMD RDNA 3 / 3.5 显卡（当前识别：{}）{}。本软件需要 AMD RX 7600–7900 XTX、PRO W7700–W7900 或 Ryzen AI Max（Radeon 8050S / 8060S）显卡与 AMD Adrenalin 驱动。",
                    raw_name, err_suffix_zh
                ),
                format!(
                    "No compatible AMD RDNA 3 / 3.5 GPU detected (found: {}){}. Requires AMD RX 7600–7900 XTX, PRO W7700–W7900, or Ryzen AI Max (Radeon 8050S / 8060S) with AMD Adrenalin drivers.",
                    raw_name, err_suffix_en
                ),
            )
        }
    };

    HardwareProbeResult {
        gpu_summary: raw_name.to_string(),
        recommended_backend: backend,
        gpu_vendor: vendor.to_string(),
        gpu_arch: String::new(),
        vram_total_bytes: 0,
        hip_runtime_ready: false,
        hardware_status: "unsupported".to_string(),
        hardware_warning_zh: Some(warn_zh),
        hardware_warning_en: Some(warn_en),
        supported_arches,
    }
}

#[cfg(target_os = "windows")]
fn find_amd_probe_exe(resource_dir: Option<&Path>, project_root: &Path) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(res) = resource_dir {
        candidates.push(res.join("resources").join("win-amd").join("amd_gpu_probe.exe"));
        candidates.push(res.join("win-amd").join("amd_gpu_probe.exe"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("resources").join("win-amd").join("amd_gpu_probe.exe"));
            candidates.push(dir.join("amd_gpu_probe.exe"));
        }
    }
    candidates.push(
        project_root
            .join("apps")
            .join("desktop")
            .join("src-tauri")
            .join("resources")
            .join("win-amd")
            .join("amd_gpu_probe.exe"),
    );
    candidates.push(
        project_root
            .join("build")
            .join("windows-amd")
            .join("bin")
            .join("amd_gpu_probe.exe"),
    );
    candidates.into_iter().find(|p| p.is_file())
}

#[cfg(target_os = "windows")]
fn run_amd_hip_probe(probe_exe: &Path) -> Option<HipProbeOutput> {
    let mut cmd = Command::new(probe_exe);
    if let Some(dir) = probe_exe.parent() {
        cmd.current_dir(dir);
    }
    cmd.creation_flags(0x08000000);
    let out = cmd.output().ok()?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let line = stdout.lines().rev().find(|l| l.trim_start().starts_with('{'))?;
    serde_json::from_str::<HipProbeOutput>(line).ok()
}

#[cfg(target_os = "windows")]
fn probe_fallback_gpu_windows() -> (Option<String>, bool) {
    // 1. Check nvidia-smi first (fast and gives exact VRAM if NVIDIA card is installed).
    let mut nv = Command::new("nvidia-smi");
    nv.args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]);
    nv.creation_flags(0x08000000);
    if let Ok(out) = nv.output() {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            if let Some(first) = text.lines().next() {
                let parts: Vec<&str> = first.split(',').map(|s| s.trim()).collect();
                if parts.len() >= 2 {
                    if let Ok(mib) = parts[1].parse::<f64>() {
                        return (Some(format!("{} · {:.0} GB", parts[0], mib / 1024.0)), true);
                    }
                }
                let trimmed = first.trim();
                if !trimmed.is_empty() {
                    return (Some(trimmed.to_string()), true);
                }
            }
        }
    }

    // 2. Fallback to Windows WMI display adapter query (ignoring virtual/basic adapters).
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
                let is_nv = detect_vendor_from_name(&gpu) == "nvidia";
                return (Some(gpu), is_nv);
            }
        }
    }
    (None, false)
}

pub fn probe_hardware(
    resource_dir: Option<&Path>,
    project_root: &Path,
    is_nvidia_pkg: bool,
) -> HardwareProbeResult {
    #[cfg(target_os = "macos")]
    {
        let _ = (resource_dir, project_root, is_nvidia_pkg);
        let brand = Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            .ok()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Apple Silicon".to_string());
        let mem_bytes = Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<u64>().ok())
            .unwrap_or(0);
        let summary = if mem_bytes > 0 {
            format!("{} · {} Unified", brand, format_gib(mem_bytes))
        } else {
            brand.clone()
        };
        let (hw_status, warn_zh, warn_en) = if mem_bytes > 0 && mem_bytes < RECOMMENDED_VRAM_BYTES {
            (
                "limited_vram".to_string(),
                Some(format!(
                    "检测到 {}（{} 统一内存），低于推荐的 16 GB：可运行 Loxi-Edit 与 WearAct，运行 Vidu-S3 / Realita H3 时建议使用 Q4 量化并关闭其他大型应用。",
                    brand,
                    format_gib(mem_bytes)
                )),
                Some(format!(
                    "Detected {} ({} unified memory), below recommended 16 GB: Loxi-Edit and WearAct should run; prefer Q4 weights for Vidu-S3 / Realita H3.",
                    brand,
                    format_gib(mem_bytes)
                )),
            )
        } else {
            ("supported".to_string(), None, None)
        };
        return HardwareProbeResult {
            gpu_summary: summary,
            recommended_backend: "Apple Silicon (MLX Metal)".to_string(),
            gpu_vendor: "apple".to_string(),
            gpu_arch: std::env::consts::ARCH.to_string(),
            vram_total_bytes: mem_bytes,
            hip_runtime_ready: true,
            hardware_status: hw_status,
            hardware_warning_zh: warn_zh,
            hardware_warning_en: warn_en,
            supported_arches: vec!["arm64-mlx".to_string()],
        };
    }

    #[cfg(target_os = "windows")]
    {
        if is_nvidia_pkg {
            let (gpu_opt, is_nv) = probe_fallback_gpu_windows();
            let gpu = gpu_opt.unwrap_or_else(|| "CPU / Auto".to_string());
            return HardwareProbeResult {
                gpu_summary: gpu,
                recommended_backend: if is_nv {
                    "NVIDIA CUDA".to_string()
                } else {
                    "Windows GPU / ONNX".to_string()
                },
                gpu_vendor: if is_nv { "nvidia" } else { "unknown" }.to_string(),
                gpu_arch: String::new(),
                vram_total_bytes: 0,
                hip_runtime_ready: false,
                hardware_status: if is_nv { "supported" } else { "unsupported" }.to_string(),
                hardware_warning_zh: None,
                hardware_warning_en: None,
                supported_arches: Vec::new(),
            };
        }

        let hip_probe = find_amd_probe_exe(resource_dir, project_root)
            .and_then(|exe| run_amd_hip_probe(&exe));
        let (fallback_gpu, fallback_is_nv) = if hip_probe.as_ref().is_some_and(|p| p.ok && !p.devices.is_empty()) {
            (None, false)
        } else {
            probe_fallback_gpu_windows()
        };
        return classify_amd_windows_hardware(
            hip_probe.as_ref(),
            fallback_gpu.as_deref(),
            fallback_is_nv,
        );
    }

    #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
    {
        let _ = (resource_dir, project_root, is_nvidia_pkg);
        if let Ok(out) = Command::new("nvidia-smi")
            .args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
            .output()
        {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout);
                if let Some(first) = text.lines().next() {
                    let parts: Vec<&str> = first.split(',').map(|s| s.trim()).collect();
                    let summary = if parts.len() >= 2 {
                        if let Ok(mib) = parts[1].parse::<f64>() {
                            format!("{} · {:.0} GB", parts[0], mib / 1024.0)
                        } else {
                            first.trim().to_string()
                        }
                    } else {
                        first.trim().to_string()
                    };
                    return HardwareProbeResult {
                        gpu_summary: summary,
                        recommended_backend: "NVIDIA CUDA".to_string(),
                        gpu_vendor: "nvidia".to_string(),
                        gpu_arch: String::new(),
                        vram_total_bytes: 0,
                        hip_runtime_ready: false,
                        hardware_status: "supported".to_string(),
                        hardware_warning_zh: None,
                        hardware_warning_en: None,
                        supported_arches: Vec::new(),
                    };
                }
            }
        }
        HardwareProbeResult {
            gpu_summary: "CPU / Auto".to_string(),
            recommended_backend: "Native".to_string(),
            gpu_vendor: "unknown".to_string(),
            gpu_arch: String::new(),
            vram_total_bytes: 0,
            hip_runtime_ready: false,
            hardware_status: "supported".to_string(),
            hardware_warning_zh: None,
            hardware_warning_en: None,
            supported_arches: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_probe(name: &str, arch: &str, vram_gib: u64) -> HipProbeOutput {
        HipProbeOutput {
            ok: true,
            driver_version: 60241134,
            runtime_version: 60241134,
            device_count: 1,
            error_code: 0,
            error: None,
            devices: vec![HipProbeDevice {
                index: 0,
                name: name.to_string(),
                gcn_arch_name: arch.to_string(),
                total_global_mem: vram_gib * 1024 * 1024 * 1024,
                multi_processor_count: 40,
                integrated: arch.starts_with("gfx115"),
            }],
        }
    }

    #[test]
    fn supported_rdna35_and_rdna3_high_vram() {
        let p = make_probe("AMD Radeon(TM) 8060S Graphics", "gfx1151", 64);
        let res = classify_amd_windows_hardware(Some(&p), None, false);
        assert_eq!(res.hardware_status, "supported");
        assert_eq!(res.gpu_arch, "gfx1151");
        assert_eq!(res.gpu_vendor, "amd");
        assert!(res.hip_runtime_ready);
        assert!(res.hardware_warning_zh.is_none());
        assert!(res.hardware_warning_en.is_none());

        let p2 = make_probe("AMD Radeon RX 7900 XTX", "gfx1100:sramecc-", 24);
        let res2 = classify_amd_windows_hardware(Some(&p2), None, false);
        assert_eq!(res2.hardware_status, "supported");
        assert_eq!(res2.gpu_arch, "gfx1100");
        assert!(res2.hardware_warning_zh.is_none());
    }

    #[test]
    fn limited_vram_rdna3_gpu_warns_clearly() {
        let p = make_probe("AMD Radeon RX 7600", "gfx1102", 8);
        let res = classify_amd_windows_hardware(Some(&p), None, false);
        assert_eq!(res.hardware_status, "limited_vram");
        assert_eq!(res.gpu_arch, "gfx1102");
        assert!(res.hip_runtime_ready);
        assert!(res.hardware_warning_zh.as_deref().unwrap().contains("8.0 GB"));
        assert!(res.hardware_warning_en.as_deref().unwrap().contains("Loxi-Edit"));
    }

    #[test]
    fn unsupported_rdna2_and_rdna4_warn_with_reason() {
        let rdna2 = make_probe("AMD Radeon RX 6800 XT", "gfx1030", 16);
        let r2 = classify_amd_windows_hardware(Some(&rdna2), None, false);
        assert_eq!(r2.hardware_status, "unsupported");
        assert_eq!(r2.gpu_arch, "gfx1030");
        assert!(r2.hardware_warning_zh.as_deref().unwrap().contains("WMMA"));

        let rdna4 = make_probe("AMD Radeon RX 9070 XT", "gfx1201", 16);
        let r4 = classify_amd_windows_hardware(Some(&rdna4), None, false);
        assert_eq!(r4.hardware_status, "unsupported");
        assert_eq!(r4.gpu_arch, "gfx1201");
        assert!(r4.hardware_warning_zh.as_deref().unwrap().contains("RDNA 4"));
    }

    #[test]
    fn nvidia_intel_and_missing_driver_are_unsupported() {
        let failed = HipProbeOutput {
            ok: false,
            driver_version: 0,
            runtime_version: 60241134,
            device_count: 0,
            error_code: 100,
            error: Some("no ROCm-capable device is detected".to_string()),
            devices: vec![],
        };

        let nv = classify_amd_windows_hardware(Some(&failed), Some("NVIDIA GeForce RTX 4090 · 24 GB"), true);
        assert_eq!(nv.hardware_status, "unsupported");
        assert_eq!(nv.gpu_vendor, "nvidia");
        assert!(nv.hardware_warning_zh.as_deref().unwrap().contains("NVIDIA"));

        let intel = classify_amd_windows_hardware(Some(&failed), Some("Intel(R) Arc(TM) A770 Graphics"), false);
        assert_eq!(intel.hardware_status, "unsupported");
        assert_eq!(intel.gpu_vendor, "intel");
        assert!(intel.hardware_warning_zh.as_deref().unwrap().contains("Intel"));

        let amd_nodriver = classify_amd_windows_hardware(Some(&failed), Some("AMD Radeon RX 7900 XT"), false);
        assert_eq!(amd_nodriver.hardware_status, "unsupported");
        assert_eq!(amd_nodriver.gpu_vendor, "amd");
        assert!(amd_nodriver.hardware_warning_zh.as_deref().unwrap().contains("Adrenalin"));
    }
}
