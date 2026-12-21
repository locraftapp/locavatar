#!/usr/bin/env python3
"""Shared portable environment, GPU detection, NVML sampling, and VRAM budgets for LocAvatar benchmarks."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_SCRIPTS_DIR = Path(__file__).resolve().parent
H3_SCRIPTS_DIR = REPO_ROOT / "engines" / "nvidia" / "h3" / "scripts"
WEB_SERVER_DIR = REPO_ROOT / "apps" / "web" / "server"

BASE_SPECS = [
    (288, True),   # 288, 288+2x
    (384, True),   # 384, 384+2x
    (480, True),   # 480, 480+2x
    (512, True),   # 512, 512+2x
    (544, True),   # 544, 544+2x
    (640, False),  # 640
    (768, False),  # 768
]

ALL_SIZE_LABELS = [
    "288", "288+2x",
    "384", "384+2x",
    "480", "480+2x",
    "512", "512+2x",
    "544", "544+2x",
    "640", "768",
]


def default_benchmark_dir() -> Path:
    env = os.environ.get("LOCAVATAR_BENCHMARK_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return (REPO_ROOT.parent / "official_benchmark").resolve()


def default_s3_models() -> Path:
    env = os.environ.get("LOCAVATAR_S3_MODELS")
    if env:
        return Path(env).expanduser().resolve()
    return (REPO_ROOT.parent / "models" / "avatar-mini-int4").resolve()


def default_h3_models() -> Path:
    env = os.environ.get("LOCAVATAR_H3_MODELS")
    if env:
        return Path(env).expanduser().resolve()
    for name in ("h3-realtime", "SenseNova-Realita-V1.0-Comfyui"):
        cand = (REPO_ROOT.parent / "models" / name).resolve()
        if cand.is_dir():
            return cand
    return (REPO_ROOT.parent / "models" / "h3-realtime").resolve()


def default_orig_h3_dit() -> Path:
    env = os.environ.get("LOCAVATAR_ORIG_H3_DIT")
    if env:
        return Path(env).expanduser().resolve()
    fname = "minimax_h3_ref2va_pi15_2step_dwd_nvfp4_convrot.safetensors"
    for cand in (
        default_h3_models() / "diffusion_models" / fname,
        REPO_ROOT.parent / "models" / "MiniMax-H3" / "diffusion_models" / fname,
    ):
        if cand.is_file():
            return cand.resolve()
    return (default_h3_models() / "diffusion_models" / fname).resolve()


def detect_gpu_info(device_idx: int = 0) -> dict:
    """Query GPU model name, compute capability, and total VRAM via nvidia-smi."""
    info = {
        "name": "NVIDIA GPU",
        "sm_major": 0,
        "sm_minor": 0,
        "sm": "unknown",
        "total_mib": 24576.0,
        "vram_gib": 24.0,
        "is_blackwell": False,
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={device_idx}",
                "--query-gpu=name,compute_cap,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 3:
                name = parts[0]
                maj, minr = (int(x) for x in parts[1].split(".")[:2])
                total_mib = float(parts[2])
                info.update({
                    "name": name,
                    "sm_major": maj,
                    "sm_minor": minr,
                    "sm": f"sm_{maj}{minr}",
                    "total_mib": total_mib,
                    "vram_gib": round(total_mib / 1024.0, 2),
                    "is_blackwell": maj >= 12,
                })
    except Exception:
        pass
    return info


def find_repo_binary(name: str, explicit: Path | str | None = None, gpu_info: dict | None = None) -> Path:
    """Locate a compiled native binary (`vidu_generate`, `h3_stream_daemon`, `h3_generate`)."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env_build = os.environ.get("LOCAVATAR_BUILD_DIR")
    if env_build:
        candidates.append(Path(env_build).expanduser() / "bin" / name)

    gi = gpu_info or detect_gpu_info()
    sm_tag = f"sm{gi['sm_major']}{gi['sm_minor']}" if gi.get("sm_major") else ""
    rel_dirs: list[str] = []
    if sm_tag:
        rel_dirs.extend([f"build-{sm_tag}-h3/bin", f"build-{sm_tag}/bin"])
    rel_dirs.extend([
        "build/bin",
        "build-sm89-h3/bin",
        "build-sm89/bin",
        "build-sm120-h3/bin",
        "build-sm120/bin",
        "build-sm75/bin",
    ])
    seen = set()
    for rel in rel_dirs:
        if rel in seen:
            continue
        seen.add(rel)
        candidates.append(REPO_ROOT / rel / name)

    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c.resolve()
    raise FileNotFoundError(
        f"Cannot locate compiled binary '{name}'. Build it first or pass --{name.replace('_', '-')}-bin / LOCAVATAR_BUILD_DIR."
    )


def build_cuda_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Build clean LD_LIBRARY_PATH picking up .venv nvidia wheels (cuDNN 9 / CUDA 12) + toolkit libs."""
    env = dict(os.environ)
    libs: list[str] = []
    for venv_root in (REPO_ROOT / ".venv", Path(os.environ.get("VIRTUAL_ENV", "/nonexistent"))):
        if venv_root.is_dir():
            for p in sorted(venv_root.glob("lib/python*/site-packages/nvidia/*/lib")):
                if p.is_dir():
                    libs.append(str(p))
    for sys_lib in (
        "/usr/local/cuda-12.8/lib64",
        "/usr/local/cuda-12.6/lib64",
        "/usr/local/cuda-12.4/lib64",
        "/usr/local/cuda-12.1/lib64",
        "/usr/local/cuda/lib64",
        "/usr/local/nvidia/lib",
        "/usr/local/nvidia/lib64",
        "/usr/lib/x86_64-linux-gnu",
    ):
        if Path(sys_lib).is_dir():
            libs.append(sys_lib)
    existing = env.get("LD_LIBRARY_PATH", "")
    if existing:
        for p in existing.split(":"):
            if p and p not in libs and "cuda-11" not in p:
                libs.append(p)
    # Deduplicate preserving order
    dedup: list[str] = []
    for p in libs:
        if p not in dedup:
            dedup.append(p)
    if dedup:
        env["LD_LIBRARY_PATH"] = ":".join(dedup)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if extra:
        env.update(extra)
    return env


def s3_gpu_profile_flags(vidu_bin: Path, gpu_info: dict, override: str = "auto") -> list[str]:
    """Select optimal Vidu S3 --batch-daemon cache flags for SM120 (RTX 5090) vs SM89 (RTX 4090)."""
    if override == "sm120":
        return ["--cache-backbone-mxfp8", "--cache-refiner-mxfp8", "--cache-text-bf16", "--sage-attention", "all"]
    if override == "sm89":
        return ["--cache-backbone-bf16", "--sage-attention", "all"]

    mxfp8 = False
    validator = vidu_bin.with_name("vidu_validate")
    if validator.is_file():
        try:
            proc = subprocess.run(
                [str(validator), "--probe"],
                capture_output=True, text=True, timeout=10, env=build_cuda_env(),
            )
            if proc.returncode == 0 and proc.stdout.strip():
                probe = json.loads(proc.stdout.strip())
                mxfp8 = bool(probe.get("mxfp8_supported", False))
        except Exception:
            pass

    maj = int(gpu_info.get("sm_major", 0))
    vram_gib = float(gpu_info.get("vram_gib", 0.0))
    if (mxfp8 or maj >= 12) and vram_gib >= 28.0:
        return ["--cache-backbone-mxfp8", "--cache-refiner-mxfp8", "--cache-text-bf16", "--sage-attention", "all"]
    if maj >= 8 and vram_gib >= 20.0:
        # RTX 4090 / 24 GiB:
        # - Skip --cache-refiner-bf16 (~19 GiB) -> use packed INT8 refiner (~9.5 GiB) so all sizes fit.
        # - Skip --cache-text-bf16 (~17 GiB) -> keep T5Gemma compact during preencode.
        # - Use --cache-backbone-bf16 (~14 GiB) for <=384; run_s3_batch automatically drops it for >=480.
        return ["--cache-backbone-bf16", "--sage-attention", "all"]
    return ["--sage-attention", "all"] if maj >= 8 else []


def h3_stream_vram_budget(short_side: int, width: int, height: int, total_mib: float) -> dict:
    """Return safe (dit_weight_cache_mib, dit_weight_cache_reserve_mib, async_vae, mlp_chunk_rows)."""
    is_768 = (short_side >= 768 or width * height >= 900_000)
    is_640 = (short_side == 640)
    is_544 = (short_side == 544)
    if total_mib >= 28000:
        # 32 GiB tier (RTX 5090)
        return {
            "dit_weight_cache_mib": 2048 if is_768 else (10240 if is_640 else 12288),
            "dit_weight_cache_reserve_mib": 10240 if is_768 else (7168 if is_640 else 5632),
            "async_vae": (not is_768),
            "mlp_chunk_rows": 4096 if is_768 else 0,
        }
    # 24 GiB tier (RTX 4090 / 3090)
    if is_768:
        return {
            "dit_weight_cache_mib": 1024,
            "dit_weight_cache_reserve_mib": 10240,
            "async_vae": False,
            "mlp_chunk_rows": 4096,
        }
    if is_640:
        return {
            "dit_weight_cache_mib": 4096,
            "dit_weight_cache_reserve_mib": 8192,
            "async_vae": False,
            "mlp_chunk_rows": 4096,
        }
    if is_544:
        return {
            "dit_weight_cache_mib": 8192,
            "dit_weight_cache_reserve_mib": 7168,
            "async_vae": True,
            "mlp_chunk_rows": 2048,
        }
    return {
        "dit_weight_cache_mib": 10240,
        "dit_weight_cache_reserve_mib": 6144,
        "async_vae": True,
        "mlp_chunk_rows": 0,
    }


def h3_dwd_vram_budget(short_side: int, width: int, height: int, total_mib: float) -> dict:
    """Return safe (dit_weight_cache_mib, dit_weight_cache_reserve_mib, mlp_chunk_rows) for h3_generate DWD."""
    is_768 = (short_side >= 768 or width * height >= 900_000)
    is_640 = (short_side == 640)
    if total_mib >= 28000:
        # 32 GiB tier (RTX 5090)
        return {
            "dit_weight_cache_mib": 8192 if is_768 else (12288 if is_640 else 14336),
            "dit_weight_cache_reserve_mib": 6144 if is_768 else (3072 if is_640 else 2048),
            "mlp_chunk_rows": 4096 if short_side >= 544 else 0,
        }
    # 24 GiB tier (RTX 4090)
    if is_768:
        return {
            "dit_weight_cache_mib": 1024,
            "dit_weight_cache_reserve_mib": 9216,
            "mlp_chunk_rows": 4096,
        }
    if is_640:
        return {
            "dit_weight_cache_mib": 4096,
            "dit_weight_cache_reserve_mib": 7168,
            "mlp_chunk_rows": 4096,
        }
    if short_side >= 512:
        return {
            "dit_weight_cache_mib": 8192,
            "dit_weight_cache_reserve_mib": 5120,
            "mlp_chunk_rows": 4096,
        }
    return {
        "dit_weight_cache_mib": 10240,
        "dit_weight_cache_reserve_mib": 4096,
        "mlp_chunk_rows": 0,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


class _NvmlMemInfo(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class NvmlSampler:
    """Zero-VRAM background NVML memory sampler (20 ms interval)."""

    def __init__(self, device_idx: int = 0):
        self.device_idx = device_idx
        self.nvml = None
        self.handle = ctypes.c_void_p()
        try:
            self.nvml = ctypes.CDLL("libnvidia-ml.so.1")
            if self.nvml.nvmlInit_v2() != 0:
                self.nvml = None
            elif self.nvml.nvmlDeviceGetHandleByIndex_v2(device_idx, ctypes.byref(self.handle)) != 0:
                self.nvml = None
        except Exception:
            self.nvml = None
        self.total_mib = self.read_mib()[1]
        if self.total_mib <= 0:
            self.total_mib = detect_gpu_info(device_idx)["total_mib"]

    def read_mib(self) -> tuple[float, float]:
        if self.nvml is not None:
            info = _NvmlMemInfo()
            if self.nvml.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(info)) == 0:
                return info.used / 1048576.0, info.total / 1048576.0
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi", f"--id={self.device_idx}",
                    "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits",
                ],
                text=True, timeout=3, stderr=subprocess.DEVNULL,
            ).strip()
            u, t = (float(x.strip()) for x in out.splitlines()[0].split(",")[:2])
            return u, t
        except Exception:
            return 0.0, 0.0

    def sample_peak(self):
        return _PeakContext(self)

    def close(self):
        if self.nvml is not None:
            try:
                self.nvml.nvmlShutdown()
            except Exception:
                pass
            self.nvml = None


class _PeakContext:
    def __init__(self, sampler: NvmlSampler):
        self.sampler = sampler
        self.peak_mib = 0.0
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        self.peak_mib = self.sampler.read_mib()[0]
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            u = self.sampler.read_mib()[0]
            if u > self.peak_mib:
                self.peak_mib = u
            time.sleep(0.02)

    def __exit__(self, *args):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        u = self.sampler.read_mib()[0]
        if u > self.peak_mib:
            self.peak_mib = u
