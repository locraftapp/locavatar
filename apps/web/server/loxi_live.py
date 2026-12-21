"""Live Video Character Swap backend bridge for the Loxi-Edit pure C++/CUDA native engine."""

from __future__ import annotations

import asyncio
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

LOG = logging.getLogger("loxi-live")

REPO_ROOT = Path(__file__).resolve().parents[3]
ALLOWED_PRESET_FILES = {
    "input.mp4",
    "reference.png",
    "reference.jpg",
    "output_480_rt.mp4",
    "output_480_light.mp4",
    "output_384.mp4",
    "output_480.mp4",
    "output_320.mp4",
    "native_cpp.mp4",
}

# Each resolution bucket maps to (infer_w, infer_h, out_w, out_h, cas_strength)
RESOLUTION_BUCKETS: dict[str, tuple[int, int, int, int, float]] = {
    "480p_light": (480, 832, 480, 832, 0.0),
    "480p_rt": (384, 672, 480, 832, 0.38),
    "384x672": (384, 672, 384, 672, 0.0),
    "480x832": (480, 832, 480, 832, 0.0),
    "320x576": (320, 576, 320, 576, 0.0),
}


def _detect_gpu_arch_tag() -> str | None:
    try:
        import subprocess

        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()
        if out:
            return "sm" + out[0].strip().replace(".", "")
    except Exception:
        return None
    return None


def _default_native_bin() -> Path | None:
    env_bin = os.environ.get("LOXI_NATIVE_BIN", "").strip()
    if env_bin:
        return Path(env_bin)
    candidates: list[Path] = []
    arch = _detect_gpu_arch_tag()
    if arch:
        candidates.append(REPO_ROOT / f"build-loxi-{arch}" / "bin" / "loxi_native")
    candidates.extend([
        REPO_ROOT / "build-loxi-sm120" / "bin" / "loxi_native",
        REPO_ROOT / "build-loxi-sm89" / "bin" / "loxi_native",
        REPO_ROOT / "build-loxi-sm90" / "bin" / "loxi_native",
        REPO_ROOT / "build-loxi" / "bin" / "loxi_native",
        REPO_ROOT / "build" / "bin" / "loxi_native",
    ])
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _default_cudnn_lib_dir() -> str:
    env_dir = os.environ.get("LOXI_CUDNN_LIB", "").strip() or os.environ.get("WEARACT_CUDNN_LIB", "").strip()
    if env_dir:
        return env_dir
    venv_cudnn = Path(sys.executable).resolve().parent.parent / "lib"
    for p in venv_cudnn.glob("python*/site-packages/nvidia/cudnn/lib"):
        if p.is_dir():
            return str(p)
    return ""


class LoxiSwapService:
    """Manages preset browsing and pure C++/CUDA loxi_native real-time video character replacement."""

    def __init__(
        self,
        *,
        native_bin: Path | None = None,
        fp8_dir: Path | None = None,
        presets_dir: Path | None = None,
        work_dir: Path | None = None,
    ) -> None:
        self.native_bin = native_bin or _default_native_bin()
        self.fp8_dir = fp8_dir or (Path(os.environ["LOXI_FP8_DIR"]) if os.environ.get("LOXI_FP8_DIR") else None)
        self.presets_dir = presets_dir or (
            Path(os.environ["LOXI_PRESETS_DIR"]) if os.environ.get("LOXI_PRESETS_DIR") else None
        )
        self.work_dir = work_dir or (REPO_ROOT / ".cache" / "loxi_live")
        self.work_dir.mkdir(parents=True, exist_ok=True)
        (self.work_dir / "jobs").mkdir(exist_ok=True)
        self._lock = asyncio.Lock()
        self.busy = False
        self.last_metrics: dict[str, Any] | None = None

    def _model_paths(self) -> tuple[Path, Path, Path, Path] | None:
        if not self.fp8_dir or not self.fp8_dir.is_dir():
            return None
        high = self.fp8_dir / "loxi_high_fp8_e4m3.safetensors"
        low = self.fp8_dir / "loxi_low_fp8_e4m3.safetensors"
        dec = self.fp8_dir / "wan21_vae_bf16.safetensors"
        enc = self.fp8_dir / "lightvaew2_1_bf16.safetensors"
        if not enc.is_file():
            enc = dec
        if high.is_file() and low.is_file() and enc.is_file() and dec.is_file():
            return high, low, enc, dec
        return None

    def is_ready(self) -> bool:
        return bool(self.native_bin and self.native_bin.is_file() and self._model_paths() is not None)

    def list_presets(self) -> list[dict[str, Any]]:
        if not self.presets_dir or not self.presets_dir.is_dir():
            return []
        meta_file = self.presets_dir / "presets.json"
        meta_by_id: dict[str, dict[str, Any]] = {}
        if meta_file.is_file():
            try:
                for item in json.loads(meta_file.read_text(encoding="utf-8")):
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
            cached_outputs: dict[str, str] = {}
            cached_metrics_by_res: dict[str, Any] = {}
            for key, fname in (
                ("480p_light", "output_480_light.mp4"),
                ("480p_rt", "output_480_rt.mp4"),
                ("384x672", "output_384.mp4"),
                ("480x832", "output_480.mp4"),
                ("320x576", "output_320.mp4"),
            ):
                if (cdir / fname).is_file():
                    cached_outputs[key] = f"/api/swap/asset/{cid}/{fname}"
                jpath = cdir / fname.replace(".mp4", ".json")
                if jpath.is_file():
                    try:
                        cached_metrics_by_res[key] = json.loads(jpath.read_text(encoding="utf-8"))
                    except Exception:
                        pass
            if not cached_outputs and (cdir / "native_cpp.mp4").is_file():
                cached_outputs["480x832"] = f"/api/swap/asset/{cid}/native_cpp.mp4"
            presets.append({
                "id": cid,
                "title_zh": m.get("title_zh", cid),
                "title_en": m.get("title_en", cid),
                "tag": m.get("tag", "Official"),
                "input_url": f"/api/swap/asset/{cid}/input.mp4",
                "ref_url": f"/api/swap/asset/{cid}/{ref_img.name}",
                "cached_outputs": cached_outputs,
                "cached_metrics": cached_metrics_by_res,
            })
        return presets

    async def status(self, _request: web.Request) -> web.Response:
        return web.json_response({
            "available": self.is_ready(),
            "busy": self.busy,
            "engine_name": "Loxi-Edit (Pure C++/CUDA FP8 + SageAttention INT8 + Wan2.1 VAE)",
            "repo_url": "https://github.com/locraftapp/locavatar",
            "upstream_url": "https://github.com/Soul-AILab/Loxi-Edit",
            "resolutions": list(RESOLUTION_BUCKETS.keys()),
            "default_resolution": "480p_rt",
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
        if filename not in {"input.mp4", "ref.png", "output.mp4"} or not re.fullmatch(r"[a-f0-9]{12}", job_id):
            raise web.HTTPNotFound()
        path = (self.work_dir / "jobs" / job_id / filename).resolve()
        if not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def run_swap(self, request: web.Request) -> web.Response:
        if not self.is_ready():
            raise web.HTTPServiceUnavailable(
                text="Loxi-Edit native engine not configured (set LOXI_NATIVE_BIN and LOXI_FP8_DIR)."
            )
        reader = await request.multipart()
        fields: dict[str, str] = {}
        video_bytes: bytes | None = None
        ref_bytes: bytes | None = None

        while True:
            part = await reader.next()
            if part is None:
                break
            name = part.name or ""
            if name == "video":
                video_bytes = await part.read(decode=False)
            elif name == "ref":
                ref_bytes = await part.read(decode=False)
            else:
                fields[name] = (await part.text()).strip()

        preset_id = fields.get("preset_id", "")
        ref_preset_id = fields.get("ref_preset_id", preset_id)
        resolution = fields.get("resolution", "480p_rt")
        if resolution not in RESOLUTION_BUCKETS:
            resolution = "480p_rt"
        width, height, out_width, out_height, cas_strength = RESOLUTION_BUCKETS[resolution]
        max_frames = max(9, min(330, int(fields.get("max_frames", "125") or "125")))
        use_cached = fields.get("use_cached", "0") == "1"

        job_id = uuid.uuid4().hex[:12]
        job_dir = self.work_dir / "jobs" / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        in_video = job_dir / "input.mp4"
        in_ref = job_dir / "ref.png"
        out_mp4 = job_dir / "output.mp4"

        preset_dir = (
            (self.presets_dir / preset_id)
            if (self.presets_dir and preset_id and "/" not in preset_id and ".." not in preset_id)
            else None
        )
        ref_dir = (
            (self.presets_dir / ref_preset_id)
            if (self.presets_dir and ref_preset_id and "/" not in ref_preset_id and ".." not in ref_preset_id)
            else preset_dir
        )

        if video_bytes:
            in_video.write_bytes(video_bytes)
        elif preset_dir and (preset_dir / "input.mp4").is_file():
            shutil.copy2(preset_dir / "input.mp4", in_video)
        else:
            raise web.HTTPBadRequest(text="Provide either a preset_id or uploaded driving video.")

        if ref_bytes:
            in_ref.write_bytes(ref_bytes)
        elif ref_dir:
            rsrc = (ref_dir / "reference.png") if (ref_dir / "reference.png").is_file() else (ref_dir / "reference.jpg")
            if not rsrc.is_file():
                raise web.HTTPBadRequest(text="Missing reference character image for preset.")
            shutil.copy2(rsrc, in_ref)
        else:
            raise web.HTTPBadRequest(text="Provide either a ref_preset_id or uploaded reference character image.")

        # Optional cached fast-path for unmodified presets
        res_fname = {
            "480p_light": "output_480_light.mp4",
            "480p_rt": "output_480_rt.mp4",
            "384x672": "output_384.mp4",
            "480x832": "output_480.mp4",
            "320x576": "output_320.mp4",
        }[resolution]
        if (
            use_cached
            and not video_bytes
            and not ref_bytes
            and preset_dir is not None
            and preset_dir == ref_dir
            and (preset_dir / res_fname).is_file()
        ):
            jpath = preset_dir / res_fname.replace(".mp4", ".json")
            metrics = json.loads(jpath.read_text(encoding="utf-8")) if jpath.is_file() else {}
            rname = "reference.png" if (preset_dir / "reference.png").is_file() else "reference.jpg"
            return web.json_response({
                "job_id": preset_id,
                "cached": True,
                "resolution": resolution,
                "input_url": f"/api/swap/asset/{preset_id}/input.mp4",
                "ref_url": f"/api/swap/asset/{preset_id}/{rname}",
                "output_url": f"/api/swap/asset/{preset_id}/{res_fname}",
                "metrics": metrics,
            })

        async with self._lock:
            self.busy = True
            try:
                high_p, low_p, enc_p, dec_p = self._model_paths()  # type: ignore[misc]
                if resolution == "480p_light":
                    if enc_p == dec_p:
                        raise web.HTTPBadRequest(text="Light 24-ch requires lightvaew2_1_bf16.safetensors")
                    dec_p = enc_p
                env = dict(os.environ)
                cudnn_dir = _default_cudnn_lib_dir()
                if cudnn_dir:
                    env["LD_LIBRARY_PATH"] = f"{cudnn_dir}:{env.get('LD_LIBRARY_PATH', '')}"

                cmd_args = [
                    str(self.native_bin),
                    "--high", str(high_p),
                    "--low", str(low_p),
                    "--vae-enc", str(enc_p),
                    "--vae-dec", str(dec_p),
                    "--input-video", str(in_video),
                    "--ref-image", str(in_ref),
                    "--width", str(width),
                    "--height", str(height),
                    "--out-width", str(out_width),
                    "--out-height", str(out_height),
                    "--cas", f"{cas_strength:.2f}",
                    "--max-frames", str(max_frames),
                    "--warmup", "1",
                    "--out-mp4", str(out_mp4),
                ]
                if os.environ.get("LOXI_PERSON_GATE", "1") != "0":
                    gate_py = REPO_ROOT / "engines" / "nvidia" / "loxi-edit" / "person_gate.py"
                    if gate_py.is_file():
                        try:
                            gproc = await asyncio.create_subprocess_exec(
                                sys.executable, str(gate_py),
                                "--input-video", str(in_video),
                                "--width", str(width),
                                "--height", str(height),
                                "--max-frames", str(max_frames),
                                stdout=asyncio.subprocess.PIPE,
                                stderr=asyncio.subprocess.PIPE,
                            )
                            gout, _ = await gproc.communicate()
                            if gproc.returncode == 0:
                                gres = json.loads(gout.decode(errors="ignore").strip().splitlines()[-1])
                                seg_arg = gres.get("arg", "")
                                if seg_arg:
                                    cmd_args += ["--active-segments", seg_arg]
                        except Exception as ge:
                            LOG.warning("person_gate skipped: %s", ge)

                proc = await asyncio.create_subprocess_exec(
                    *cmd_args,
                    env=env,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout_b, stderr_b = await proc.communicate()
                stdout = stdout_b.decode(errors="ignore")
                if proc.returncode != 0 or not out_mp4.is_file():
                    raise web.HTTPInternalServerError(
                        text=f"loxi_native failed (rc={proc.returncode}): {stderr_b.decode(errors='ignore')[-500:]}"
                    )
                m = re.search(r"=== LOXI-EDIT NATIVE C\+\+/CUDA SUMMARY ===\s*(\{.*?\})", stdout, re.S)
                metrics = json.loads(m.group(1)) if m else {}
                self.last_metrics = metrics
            finally:
                self.busy = False

        return web.json_response({
            "job_id": job_id,
            "cached": False,
            "resolution": resolution,
            "input_url": f"/api/swap/job/{job_id}/input.mp4",
            "ref_url": f"/api/swap/job/{job_id}/ref.png",
            "output_url": f"/api/swap/job/{job_id}/output.mp4",
            "metrics": metrics,
        })

    def register_routes(self, app: web.Application) -> None:
        app.router.add_get("/api/swap/status", self.status)
        app.router.add_post("/api/swap/run", self.run_swap)
        app.router.add_get("/api/swap/asset/{preset_id}/{filename}", self.serve_preset_asset)
        app.router.add_get("/api/swap/job/{job_id}/{filename}", self.serve_job_file)


def main() -> None:
    import argparse
    import wearact_live

    parser = argparse.ArgumentParser(description="Standalone LocAvatar Live Character Swap Web Demo (Loxi-Edit C++/CUDA)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8894)
    parser.add_argument("--dist", type=Path, default=REPO_ROOT / "apps" / "web" / "dist")
    parser.add_argument("--native-bin", type=Path, default=None)
    parser.add_argument("--fp8-dir", type=Path, default=None)
    parser.add_argument("--presets-dir", type=Path, default=None)
    parser.add_argument("--benchmark-dir", type=Path, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = web.Application(client_max_size=64 * 1024 * 1024)

    swap_svc = LoxiSwapService(
        native_bin=args.native_bin,
        fp8_dir=args.fp8_dir,
        presets_dir=args.presets_dir,
    )
    swap_svc.register_routes(app)

    tryon_svc = wearact_live.WearActTryOnService()
    tryon_svc.register_routes(app)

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

    LOG.info(
        "Starting LocAvatar Live Swap Demo on http://%s:%d (swap_ready=%s, tryon_ready=%s)",
        args.host,
        args.port,
        swap_svc.is_ready(),
        tryon_svc.is_ready(),
    )
    web.run_app(app, host=args.host, port=args.port, access_log_format='%a %t "%r" %s %b')


if __name__ == "__main__":
    main()
