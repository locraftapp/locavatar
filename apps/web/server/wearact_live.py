"""Live Virtual Try-On backend bridge for the WearAct-480p pure C++/CUDA native engine."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any

from aiohttp import web

LOG = logging.getLogger("wearact-live")

REPO_ROOT = Path(__file__).resolve().parents[3]
WEARACT_DIR = REPO_ROOT / "engines" / "nvidia" / "wearact"
ALLOWED_PRESET_FILES = {"input.mp4", "reference.png", "reference.jpg", "native_cpp.mp4", "official_bf16.mp4"}


def _detect_gpu_arch_tag() -> str | None:
    try:
        import subprocess
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True, timeout=3, stderr=subprocess.DEVNULL,
        ).strip().splitlines()
        if out:
            return "sm" + out[0].strip().replace(".", "")
    except Exception:
        return None
    return None


def _default_native_bin() -> Path | None:
    env_bin = os.environ.get("WEARACT_NATIVE_BIN", "").strip()
    if env_bin:
        return Path(env_bin)
    candidates: list[Path] = []
    arch = _detect_gpu_arch_tag()
    if arch:
        candidates.append(REPO_ROOT / f"build-wearact-{arch}" / "bin" / "wearact_native")
    candidates.extend([
        REPO_ROOT / "build-wearact-sm120" / "bin" / "wearact_native",
        REPO_ROOT / "build-wearact-sm89" / "bin" / "wearact_native",
        REPO_ROOT / "build-wearact-sm90" / "bin" / "wearact_native",
        REPO_ROOT / "build-wearact" / "bin" / "wearact_native",
        REPO_ROOT / "build" / "bin" / "wearact_native",
    ])
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _default_cudnn_lib_dir() -> str:
    env_dir = os.environ.get("WEARACT_CUDNN_LIB", "").strip()
    if env_dir:
        return env_dir
    venv_cudnn = Path(sys.executable).resolve().parent.parent / "lib"
    for p in venv_cudnn.glob("python*/site-packages/nvidia/cudnn/lib"):
        if p.is_dir():
            return str(p)
    return ""


class WearActTryOnService:
    """Manages preset browsing, prompt encoding cache, and pure C++/CUDA wearact_native jobs."""

    def __init__(
        self,
        *,
        native_bin: Path | None = None,
        fp8_dir: Path | None = None,
        base_dir: Path | None = None,
        presets_dir: Path | None = None,
        work_dir: Path | None = None,
    ) -> None:
        self.native_bin = native_bin or _default_native_bin()
        self.fp8_dir = fp8_dir or (Path(os.environ["WEARACT_FP8_DIR"]) if os.environ.get("WEARACT_FP8_DIR") else None)
        self.base_dir = base_dir or (Path(os.environ["WEARACT_BASE_DIR"]) if os.environ.get("WEARACT_BASE_DIR") else None)
        self.presets_dir = presets_dir or (Path(os.environ["WEARACT_PRESETS_DIR"]) if os.environ.get("WEARACT_PRESETS_DIR") else None)
        self.work_dir = work_dir or (REPO_ROOT / ".cache" / "wearact_live")
        self.work_dir.mkdir(parents=True, exist_ok=True)
        (self.work_dir / "cond_cache").mkdir(exist_ok=True)
        (self.work_dir / "jobs").mkdir(exist_ok=True)
        self._lock = asyncio.Lock()
        self.busy = False
        self.last_metrics: dict[str, Any] | None = None

    def _model_paths(self) -> tuple[Path, Path, Path] | None:
        if not self.fp8_dir or not self.fp8_dir.is_dir():
            return None
        dit = self.fp8_dir / "wearact-480p-fp8-e4m3.safetensors"
        enc = self.fp8_dir / "wan22_vae_encoder_bf16.safetensors"
        dec = self.fp8_dir / "lightvae_wan22_64ch_decoder.safetensors"
        if dit.is_file() and enc.is_file() and dec.is_file():
            return dit, enc, dec
        return None

    def is_ready(self) -> bool:
        return bool(self.native_bin and self.native_bin.is_file() and self._model_paths() is not None)

    def list_presets(self) -> list[dict[str, Any]]:
        if not self.presets_dir or not self.presets_dir.is_dir():
            return []
        results_json = self.presets_dir.parent / "results.json"
        meta_by_id: dict[str, dict[str, Any]] = {}
        if results_json.is_file():
            try:
                for item in json.loads(results_json.read_text(encoding="utf-8")):
                    meta_by_id[str(item["id"])] = item
            except Exception:
                pass

        presets: list[dict[str, Any]] = []
        for cdir in sorted(self.presets_dir.iterdir()):
            if not cdir.is_dir():
                continue
            in_mp4 = cdir / "input.mp4"
            ref_img = (cdir / "reference.png") if (cdir / "reference.png").is_file() else (cdir / "reference.jpg")
            if not in_mp4.is_file() or not ref_img.is_file():
                continue
            cid = cdir.name
            m = meta_by_id.get(cid, {})
            prompt_en = m.get("prompt_en") or (
                (cdir / "prompt.txt").read_text(encoding="utf-8").strip() if (cdir / "prompt.txt").is_file() else ""
            )
            prompt_zh = m.get("prompt_zh") or (
                (cdir / "prompt_zh.txt").read_text(encoding="utf-8").strip() if (cdir / "prompt_zh.txt").is_file() else prompt_en
            )
            native_mp4 = cdir / "native_cpp.mp4"
            native_json = cdir / "native_cpp.json"
            cached_metrics = None
            if native_json.is_file():
                try:
                    cached_metrics = json.loads(native_json.read_text(encoding="utf-8"))
                except Exception:
                    pass
            presets.append({
                "id": cid,
                "title_zh": m.get("title_zh", cid),
                "title_en": m.get("title_en", cid),
                "tag": m.get("tag", "Official"),
                "prompt_en": prompt_en,
                "prompt_zh": prompt_zh,
                "input_url": f"/api/tryon/asset/{cid}/input.mp4",
                "garment_url": f"/api/tryon/asset/{cid}/{ref_img.name}",
                "cached_output_url": f"/api/tryon/asset/{cid}/native_cpp.mp4" if native_mp4.is_file() else None,
                "cached_metrics": cached_metrics,
                "has_cond": (cdir / "cond.safetensors").is_file(),
            })
        return presets

    async def status(self, request: web.Request) -> web.Response:
        return web.json_response({
            "available": self.is_ready(),
            "busy": self.busy,
            "engine_name": "WearAct-480p (Pure C++/CUDA FP8 + LightVAE)",
            "repo_url": "https://github.com/locraftapp/locavatar",
            "hf_model_url": "https://huggingface.co/locraftapp/wearact-480p-fp8",
            "presets": self.list_presets(),
            "last_metrics": self.last_metrics,
        })

    async def serve_preset_asset(self, request: web.Request) -> web.StreamResponse:
        preset_id = request.match_info["preset_id"]
        filename = request.match_info["filename"]
        if not self.presets_dir or filename not in ALLOWED_PRESET_FILES or "/" in preset_id or ".." in preset_id:
            raise web.HTTPNotFound()
        path = (self.presets_dir / preset_id / filename).resolve()
        if not path.is_file() or not str(path).startswith(str(self.presets_dir.resolve())):
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def serve_job_file(self, request: web.Request) -> web.StreamResponse:
        job_id = request.match_info["job_id"]
        filename = request.match_info["filename"]
        if filename not in {"input.mp4", "garment.png", "output.mp4"} or not re.fullmatch(r"[a-f0-9]{12}", job_id):
            raise web.HTTPNotFound()
        path = (self.work_dir / "jobs" / job_id / filename).resolve()
        if not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def _ensure_cond(self, prompt_en: str, preset_cond: Path | None) -> Path:
        if preset_cond and preset_cond.is_file():
            return preset_cond
        key = hashlib.sha256(prompt_en.strip().encode("utf-8")).hexdigest()[:16]
        cached = self.work_dir / "cond_cache" / f"{key}.safetensors"
        if cached.is_file():
            return cached
        if not self.base_dir or not self.base_dir.is_dir():
            raise web.HTTPBadRequest(text="WEARACT_BASE_DIR (Wan2.2-TI2V-5B) is required to encode new prompts.")
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            str(WEARACT_DIR / "encode_prompt.py"),
            "--base-dir", str(self.base_dir),
            "--prompt", prompt_en,
            "--out", str(cached),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await proc.communicate()
        if proc.returncode != 0 or not cached.is_file():
            raise web.HTTPInternalServerError(text=f"Prompt encoding failed: {stderr.decode(errors='ignore')[-500:]}")
        return cached

    async def run_tryon(self, request: web.Request) -> web.Response:
        if not self.is_ready():
            raise web.HTTPServiceUnavailable(
                text="WearAct native engine not configured (set WEARACT_NATIVE_BIN and WEARACT_FP8_DIR)."
            )
        reader = await request.multipart()
        fields: dict[str, str] = {}
        video_bytes: bytes | None = None
        garment_bytes: bytes | None = None

        while True:
            part = await reader.next()
            if part is None:
                break
            name = part.name or ""
            if name == "video":
                video_bytes = await part.read(decode=False)
            elif name == "garment":
                garment_bytes = await part.read(decode=False)
            else:
                fields[name] = (await part.text()).strip()

        preset_id = fields.get("preset_id", "")
        garment_preset_id = fields.get("garment_preset_id", preset_id)
        prompt = fields.get("prompt", "")
        max_frames = max(13, min(330, int(fields.get("max_frames", "125") or "125")))
        use_cached = fields.get("use_cached", "0") == "1"

        job_id = uuid.uuid4().hex[:12]
        job_dir = self.work_dir / "jobs" / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        in_video = job_dir / "input.mp4"
        in_garment = job_dir / "garment.png"
        out_mp4 = job_dir / "output.mp4"

        preset_dir = (self.presets_dir / preset_id) if (self.presets_dir and preset_id and "/" not in preset_id) else None
        garment_dir = (self.presets_dir / garment_preset_id) if (self.presets_dir and garment_preset_id and "/" not in garment_preset_id) else preset_dir

        if video_bytes:
            in_video.write_bytes(video_bytes)
        elif preset_dir and (preset_dir / "input.mp4").is_file():
            shutil.copy2(preset_dir / "input.mp4", in_video)
        else:
            raise web.HTTPBadRequest(text="Provide either a preset_id or uploaded video file.")

        if garment_bytes:
            in_garment.write_bytes(garment_bytes)
        elif garment_dir:
            gsrc = (garment_dir / "reference.png") if (garment_dir / "reference.png").is_file() else (garment_dir / "reference.jpg")
            if not gsrc.is_file():
                raise web.HTTPBadRequest(text="Missing garment image for preset.")
            shutil.copy2(gsrc, in_garment)
        else:
            raise web.HTTPBadRequest(text="Provide either a garment_preset_id or uploaded garment image.")

        if not prompt and garment_dir and (garment_dir / "prompt.txt").is_file():
            prompt = (garment_dir / "prompt.txt").read_text(encoding="utf-8").strip()
        if not prompt:
            prompt = "Replace the person's outfit with the garment in [image1], preserving identity, pose, and background."

        # Fast path: if exact unmodified preset has pre-rendered native_cpp.mp4 and caller allows cached preview.
        if (
            use_cached
            and not video_bytes
            and not garment_bytes
            and preset_dir is not None
            and preset_dir == garment_dir
            and (preset_dir / "native_cpp.mp4").is_file()
            and (preset_dir / "native_cpp.json").is_file()
        ):
            metrics = json.loads((preset_dir / "native_cpp.json").read_text(encoding="utf-8"))
            return web.json_response({
                "job_id": preset_id,
                "cached": True,
                "input_url": f"/api/tryon/asset/{preset_id}/input.mp4",
                "garment_url": f"/api/tryon/asset/{preset_id}/reference.png",
                "output_url": f"/api/tryon/asset/{preset_id}/native_cpp.mp4",
                "metrics": metrics,
            })

        preset_cond = None
        if garment_dir and (garment_dir / "cond.safetensors").is_file():
            orig_p = (garment_dir / "prompt.txt").read_text(encoding="utf-8").strip() if (garment_dir / "prompt.txt").is_file() else ""
            if prompt == orig_p:
                preset_cond = garment_dir / "cond.safetensors"

        async with self._lock:
            self.busy = True
            try:
                cond_path = await self._ensure_cond(prompt, preset_cond)
                dit_p, enc_p, dec_p = self._model_paths()  # type: ignore[misc]
                env = dict(os.environ)
                cudnn_dir = _default_cudnn_lib_dir()
                if cudnn_dir:
                    env["LD_LIBRARY_PATH"] = f"{cudnn_dir}:{env.get('LD_LIBRARY_PATH', '')}"

                proc = await asyncio.create_subprocess_exec(
                    str(self.native_bin),
                    "--dit", str(dit_p),
                    "--vae-enc", str(enc_p),
                    "--vae-dec", str(dec_p),
                    "--cond", str(cond_path),
                    "--input-video", str(in_video),
                    "--ref-image", str(in_garment),
                    "--width", "480", "--height", "832",
                    "--max-frames", str(max_frames),
                    "--out-mp4", str(out_mp4),
                    env=env,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout_b, stderr_b = await proc.communicate()
                stdout = stdout_b.decode(errors="ignore")
                if proc.returncode != 0 or not out_mp4.is_file():
                    raise web.HTTPInternalServerError(
                        text=f"wearact_native failed (rc={proc.returncode}): {stderr_b.decode(errors='ignore')[-500:]}"
                    )
                m = re.search(r"=== NATIVE C\+\+/CUDA SUMMARY ===\s*(\{.*?\})", stdout, re.S)
                metrics = json.loads(m.group(1)) if m else {}
                self.last_metrics = metrics
            finally:
                self.busy = False

        return web.json_response({
            "job_id": job_id,
            "cached": False,
            "input_url": f"/api/tryon/job/{job_id}/input.mp4",
            "garment_url": f"/api/tryon/job/{job_id}/garment.png",
            "output_url": f"/api/tryon/job/{job_id}/output.mp4",
            "metrics": metrics,
        })

    def register_routes(self, app: web.Application) -> None:
        app.router.add_get("/api/tryon/status", self.status)
        app.router.add_post("/api/tryon/run", self.run_tryon)
        app.router.add_get("/api/tryon/asset/{preset_id}/{filename}", self.serve_preset_asset)
        app.router.add_get("/api/tryon/job/{job_id}/{filename}", self.serve_job_file)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Standalone LocAvatar Live Try-On Web Demo (WearAct-480p C++/CUDA)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8894)
    parser.add_argument("--dist", type=Path, default=REPO_ROOT / "apps" / "web" / "dist")
    parser.add_argument("--native-bin", type=Path, default=None)
    parser.add_argument("--fp8-dir", type=Path, default=None)
    parser.add_argument("--base-dir", type=Path, default=None)
    parser.add_argument("--presets-dir", type=Path, default=None)
    parser.add_argument("--benchmark-dir", type=Path, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = web.Application(client_max_size=64 * 1024 * 1024)
    svc = WearActTryOnService(
        native_bin=args.native_bin,
        fp8_dir=args.fp8_dir,
        base_dir=args.base_dir,
        presets_dir=args.presets_dir,
    )
    svc.register_routes(app)

    try:
        import loxi_live
        swap_svc = loxi_live.LoxiSwapService()
        swap_svc.register_routes(app)
    except Exception:
        pass

    async def index(_req: web.Request) -> web.StreamResponse:
        return web.FileResponse(args.dist / "index.html")

    async def avatar_status(_req: web.Request) -> web.Response:
        return web.json_response({"phase": "idle", "error": None, "languages": ["zh", "en"], "busy": False})

    app.router.add_get("/api/avatar-live/status", avatar_status)
    app.router.add_get("/", index)
    app.router.add_get("/avatar-live.html", index)
    app.router.add_static("/assets", args.dist / "assets")
    bench = args.benchmark_dir or (
        Path(os.environ["LOCAVATAR_BENCHMARK_DIR"]) if os.environ.get("LOCAVATAR_BENCHMARK_DIR") else None
    )
    if bench and bench.is_dir():
        app.router.add_static("/benchmark", bench.resolve(), show_index=True)

    LOG.info("Starting LocAvatar Live Try-On Demo on http://%s:%d (ready=%s)", args.host, args.port, svc.is_ready())
    web.run_app(app, host=args.host, port=args.port, access_log_format='%a %t "%r" %s %b')


if __name__ == "__main__":
    main()

