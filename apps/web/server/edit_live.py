"""Live Video Editing backend bridge supporting live model switching between:
  1) Vidu-S3 Editing-Mini (Pure C++/CUDA INT4 Backbone + INT8 Refiner + LightVAE)
  2) JoyAI-Video-Edit-1.1 face++ (RTX 4090 FP8-Img + INT4-Txt Causal MMDiT + XVAEChunkCausal)
"""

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

LOG = logging.getLogger("edit-live")

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_STORAGE_ROOT = Path("/mnt/WujieAITeam/private/zgp/locraft/locavatar")

ALLOWED_PRESET_FILES = {
    "source.mp4",
    "official_output.mp4",
    "thumb.jpg",
    "ref1.png",
    "ref1.webp",
    "ref2.png",
    "vidu_edit.mp4",
    "joyai_edit.mp4",
}

EDIT_RESOLUTIONS: dict[str, dict[str, Any]] = {
    "480p": {"label_zh": "480p 均衡实时", "label_en": "480p Balanced", "vidu_preset": "320", "joyai_short": 480},
    "384p": {"label_zh": "384p 极速实时", "label_en": "384p Ultra-Fast", "vidu_preset": "256", "joyai_short": 384},
    "512p": {"label_zh": "512p 高清细节", "label_en": "512p High-Detail", "vidu_preset": "384", "joyai_short": 576},
    "720p": {"label_zh": "720p 官方画质 (JoyAI)", "label_en": "720p Official Quality", "vidu_preset": "384", "joyai_short": 720},
}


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


def _default_vidu_edit_bin() -> Path | None:
    env_bin = os.environ.get("VIDU_EDIT_BIN", "").strip()
    if env_bin:
        return Path(env_bin)
    cands: list[Path] = []
    arch = _detect_gpu_arch_tag()
    if arch:
        cands.append(REPO_ROOT / f"build-{arch}" / "bin" / "vidu_edit_generate")
    cands.extend([
        REPO_ROOT / "build-sm89" / "bin" / "vidu_edit_generate",
        REPO_ROOT / "build-sm120" / "bin" / "vidu_edit_generate",
        REPO_ROOT / "build" / "bin" / "vidu_edit_generate",
    ])
    for p in cands:
        if p.is_file():
            return p
    return None


def _default_vidu_edit_root() -> Path | None:
    env_dir = os.environ.get("VIDU_EDIT_MODEL_ROOT", "").strip()
    if env_dir:
        return Path(env_dir)
    for cand in (
        DEFAULT_STORAGE_ROOT / "vidu-s3-editing-mini" / "editing-mini-int4",
        REPO_ROOT.parent / "models" / "vidu-s3-editing-mini",
    ):
        if (cand / "editing-mini-int4.json").is_file():
            return cand
    return None


def _default_joyai_native_bin() -> Path | None:
    env_bin = os.environ.get("JOYAI_EDIT_BIN", "").strip()
    if env_bin:
        p = Path(env_bin)
        return p if p.is_file() else None
    cands: list[Path] = []
    arch = _detect_gpu_arch_tag()
    if arch:
        cands.append(REPO_ROOT / f"build-joyai-{arch}" / "bin" / "joyai_edit_native")
    cands.extend([
        REPO_ROOT / "build-joyai-sm89" / "bin" / "joyai_edit_native",
        REPO_ROOT / "build-joyai-sm120" / "bin" / "joyai_edit_native",
        REPO_ROOT / "build-joyai" / "bin" / "joyai_edit_native",
    ])
    for p in cands:
        if p.is_file():
            return p
    return None


def _default_joyai_paths() -> tuple[Path | None, Path | None, Path | None, Path | None]:
    base = Path(os.environ.get("JOYAI_MODEL_ROOT", str(DEFAULT_STORAGE_ROOT / "JoyAI-Video-Edit")))
    dit = Path(os.environ["JOYAI_DIT_CKPT"]) if os.environ.get("JOYAI_DIT_CKPT") else (
        base / "joyai_video_edit_1101_face++_4090.safetensors"
    )
    vae = Path(os.environ["JOYAI_VAE_DIR"]) if os.environ.get("JOYAI_VAE_DIR") else (base / "raw" / "vae")
    mimo = Path(os.environ["JOYAI_MIMO_DIR"]) if os.environ.get("JOYAI_MIMO_DIR") else (base / "MiMo-VL-7B-RL-2508")
    mimo_ckpt_env = os.environ.get("JOYAI_MIMO_CKPT", "").strip()
    if mimo_ckpt_env:
        mimo_ckpt: Path | None = Path(mimo_ckpt_env)
    elif (base / "mimo_vl_7b_fp8.safetensors").is_file():
        mimo_ckpt = base / "mimo_vl_7b_fp8.safetensors"
    elif (base / "mimo_vl_7b_int4.safetensors").is_file():
        mimo_ckpt = base / "mimo_vl_7b_int4.safetensors"
    else:
        mimo_ckpt = None
    return (
        dit if dit.is_file() else None,
        vae if (vae / "config.json").is_file() else None,
        mimo if (mimo / "config.json").is_file() else None,
        mimo_ckpt if (mimo_ckpt and mimo_ckpt.is_file()) else None,
    )


def _default_presets_dir() -> Path | None:
    env_dir = os.environ.get("LIVE_EDIT_PRESETS_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    cand = DEFAULT_STORAGE_ROOT / "live_edit_benchmark" / "cases"
    if cand.is_dir():
        return cand
    return None


def _format_vidu_editing_prompt(prompt: str, ref_count: int) -> str:
    """Wrap plain user edit instructions into Vidu-S3 Editing's 6-section contract when needed."""
    text = prompt.strip()
    if "# Multimodal Input Description" in text:
        return text
    img_lines: list[str] = []
    ret_lines: list[str] = []
    if ref_count >= 1:
        img_lines.append("<Image1>: Reference image supplying the target subject or visual attributes for <Subject1>.")
        ret_lines.append("<Image1>: attribute_transfer for the target visual appearance only; exclude reference pose and camera framing.")
    if ref_count >= 2:
        img_lines.append("<Image2>: Reference image supplying the target background or environment appearance for <Scene1>.")
        ret_lines.append("<Image2>: attribute_transfer for the target environment appearance only; exclude incidental people and camera framing.")
    img_block = ("\n" + "\n".join(img_lines)) if img_lines else ""
    ret_block = ("\n" + "\n".join(ret_lines)) if ret_lines else ""
    return (
        f"# Multimodal Input Description\n"
        f"<Video1>: The reference source video.{img_block}\n\n"
        f"# Visual Style\n"
        f"Apply the requested edit seamlessly with compatible lighting, shadows, occlusion, and edge blending: {text}\n\n"
        f"# Static Description\n"
        f"<Subject1>: The primary subject(s) in <Video1>, updated according to: {text}\n"
        f"<Scene1>: The environment and background in <Video1>, updated according to: {text}\n\n"
        f"# Retention Analysis{ret_block}\n"
        f"<Subject1>: Apply the requested subject edits while preserving original position, pose, motion, and timing.\n"
        f"<Scene1>: Apply the requested scene or style edits while preserving unedited elements and camera motion.\n"
        f"<Video1>: fully_preserved for source motion, camera movement, framing, action order, and timing outside the declared edit scope.\n\n"
        f"# Shot Overview\n"
        f"{text} Outside the explicitly edited attributes, preserve original identities, other appearance, scene, motion, camera and timing.\n\n"
        f"# Frame Overlays\n"
        f"Preserve existing screen overlays outside the declared edit scope.\n"
    )


def _default_cudnn_lib_dir() -> str:
    venv_lib = Path(sys.executable).parent.parent / "lib"
    dirs = [str(p) for p in sorted(venv_lib.glob("python*/site-packages/nvidia/*/lib")) if p.is_dir()]
    if not dirs:
        dirs = [str(p) for p in sorted((REPO_ROOT / ".venv" / "lib").glob("python*/site-packages/nvidia/*/lib")) if p.is_dir()]
    return ":".join(dirs)


class LiveEditService:
    """Manages preset browsing and live model-switched video editing (Vidu-S3 Editing-Mini / JoyAI-Video-Edit-1.1)."""

    def __init__(
        self,
        *,
        vidu_bin: Path | None = None,
        vidu_root: Path | None = None,
        presets_dir: Path | None = None,
        work_dir: Path | None = None,
    ) -> None:
        self.vidu_bin = vidu_bin or _default_vidu_edit_bin()
        self.vidu_root = vidu_root or _default_vidu_edit_root()
        self.joyai_bin = _default_joyai_native_bin()
        self.joyai_script = REPO_ROOT / "engines" / "nvidia" / "joyai-edit" / "joyai_edit_generate.py"
        self.presets_dir = presets_dir or _default_presets_dir()
        self.work_dir = work_dir or (DEFAULT_STORAGE_ROOT / "web_edit_jobs")
        self.work_dir.mkdir(parents=True, exist_ok=True)
        (self.work_dir / "jobs").mkdir(exist_ok=True)
        self._lock = asyncio.Lock()
        self.busy = False
        self.active_model = "vidu_s3_editing"
        self.last_metrics: dict[str, Any] | None = None

    def _refresh_paths(self) -> None:
        if not (self.vidu_bin and self.vidu_bin.is_file()):
            self.vidu_bin = _default_vidu_edit_bin()
        if not (self.vidu_root and (self.vidu_root / "editing-mini-int4.json").is_file()):
            self.vidu_root = _default_vidu_edit_root()
        if not (self.joyai_bin and self.joyai_bin.is_file()):
            self.joyai_bin = _default_joyai_native_bin()
        if not (self.presets_dir and self.presets_dir.is_dir()):
            self.presets_dir = _default_presets_dir()

    def vidu_ready(self) -> bool:
        self._refresh_paths()
        return bool(self.vidu_bin and self.vidu_bin.is_file() and self.vidu_root and (self.vidu_root / "editing-mini-int4.json").is_file())

    def joyai_native_ready(self) -> bool:
        self._refresh_paths()
        dit, vae, mimo, mimo_ckpt = _default_joyai_paths()
        return bool(self.joyai_bin and self.joyai_bin.is_file() and dit and vae and mimo and mimo_ckpt)

    def joyai_ready(self) -> bool:
        dit, vae, mimo, _ = _default_joyai_paths()
        return bool((self.joyai_native_ready() or self.joyai_script.is_file()) and dit and vae and mimo)

    def list_presets(self) -> list[dict[str, Any]]:
        self._refresh_paths()
        if not self.presets_dir or not self.presets_dir.is_dir():
            return []
        manifest_path = self.presets_dir / "manifest.json"
        meta_by_id: dict[str, dict[str, Any]] = {}
        ordered_dirs: list[Path] = []
        if manifest_path.is_file():
            try:
                for item in json.loads(manifest_path.read_text(encoding="utf-8")):
                    cid = str(item["id"])
                    meta_by_id[cid] = item
                    cdir = self.presets_dir / cid
                    if cdir.is_dir() and (cdir / "source.mp4").is_file():
                        ordered_dirs.append(cdir)
            except Exception:
                pass
        if not ordered_dirs:
            ordered_dirs = [
                d for d in sorted(self.presets_dir.iterdir())
                if d.is_dir() and (d / "source.mp4").is_file()
            ]

        presets: list[dict[str, Any]] = []
        for cdir in ordered_dirs:
            cid = cdir.name
            m = meta_by_id.get(cid, {})
            refs: list[str] = []
            for rname in ("ref1.png", "ref2.png"):
                if (cdir / rname).is_file():
                    refs.append(f"/api/edit/asset/{cid}/{rname}")
            cached_outputs: dict[str, str] = {}
            cached_metrics: dict[str, Any] = {}
            for model_key, fname in (
                ("vidu_s3_editing", "vidu_edit.mp4"),
                ("joyai_edit_1_1", "joyai_edit.mp4"),
            ):
                if (cdir / fname).is_file():
                    cached_outputs[model_key] = f"/api/edit/asset/{cid}/{fname}"
                jp = cdir / fname.replace(".mp4", ".json")
                if jp.is_file():
                    try:
                        cached_metrics[model_key] = json.loads(jp.read_text(encoding="utf-8"))
                    except Exception:
                        pass
            presets.append({
                "id": cid,
                "source_project": m.get("source_project", "Official"),
                "title_zh": m.get("title_zh", cid),
                "title_en": m.get("title_en", cid),
                "prompt": m.get("prompt", ""),
                "prompt_vidu": m.get("prompt_vidu", m.get("prompt", "")),
                "thumb_url": f"/api/edit/asset/{cid}/thumb.jpg" if (cdir / "thumb.jpg").is_file() else "",
                "input_url": f"/api/edit/asset/{cid}/source.mp4",
                "official_output_url": (
                    f"/api/edit/asset/{cid}/official_output.mp4" if (cdir / "official_output.mp4").is_file() else ""
                ),
                "ref_urls": refs,
                "cached_outputs": cached_outputs,
                "cached_metrics": cached_metrics,
            })
        return presets

    async def status(self, _request: web.Request) -> web.Response:
        v_ready = self.vidu_ready()
        j_ready = self.joyai_ready()
        models = [
            {
                "id": "vidu_s3_editing",
                "name_zh": "Vidu-S3 Editing-Mini (C++/CUDA INT4+INT8)",
                "name_en": "Vidu-S3 Editing-Mini (C++/CUDA INT4+INT8)",
                "available": v_ready,
                "params": "12.8B Backbone INT4 + 6.5B Refiner INT8",
                "supports_refs": 2,
                "upstream_url": "https://huggingface.co/GensPI/Vidu-S3",
            },
            {
                "id": "joyai_edit_1_1",
                "name_zh": (
                    "JoyAI-Video-Edit 1.1 face++ (纯 C++/CUDA FP8+INT4)"
                    if self.joyai_native_ready()
                    else "JoyAI-Video-Edit 1.1 face++ (FP8+INT4 4090)"
                ),
                "name_en": (
                    "JoyAI-Video-Edit 1.1 face++ (Native C++/CUDA FP8+INT4)"
                    if self.joyai_native_ready()
                    else "JoyAI-Video-Edit 1.1 face++ (FP8+INT4 4090)"
                ),
                "available": j_ready,
                "params": "16B Causal MMDiT (FP8-Img + INT4-Txt) + MiMo-VL-7B FP8",
                "supports_refs": 1,
                "upstream_url": "https://huggingface.co/jdopensource/JoyAI-Video-Edit",
            },
        ]
        default_model = "vidu_s3_editing" if v_ready else ("joyai_edit_1_1" if j_ready else "vidu_s3_editing")
        return web.json_response({
            "available": v_ready or j_ready,
            "busy": self.busy,
            "active_model": self.active_model,
            "default_model": default_model,
            "models": models,
            "resolutions": [
                {"id": k, "label_zh": v["label_zh"], "label_en": v["label_en"]}
                for k, v in EDIT_RESOLUTIONS.items()
            ],
            "default_resolution": "480p",
            "compare_report_url": "/benchmark/live_edit_compare/index.html",
            "presets": self.list_presets(),
            "last_metrics": self.last_metrics,
        })

    async def serve_preset_asset(self, request: web.Request) -> web.StreamResponse:
        self._refresh_paths()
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
        if filename not in {"input.mp4", "ref1.png", "ref2.png", "output.mp4"} or not re.fullmatch(r"[a-f0-9]{12}", job_id):
            raise web.HTTPNotFound()
        path = (self.work_dir / "jobs" / job_id / filename).resolve()
        if not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def run_edit(self, request: web.Request) -> web.Response:
        reader = await request.multipart()
        fields: dict[str, str] = {}
        video_bytes: bytes | None = None
        ref1_bytes: bytes | None = None
        ref2_bytes: bytes | None = None

        while True:
            part = await reader.next()
            if part is None:
                break
            name = part.name or ""
            if name == "video":
                video_bytes = await part.read(decode=False)
            elif name == "ref1":
                ref1_bytes = await part.read(decode=False)
            elif name == "ref2":
                ref2_bytes = await part.read(decode=False)
            else:
                fields[name] = (await part.text()).strip()

        model_id = fields.get("model", "vidu_s3_editing")
        if model_id not in ("vidu_s3_editing", "joyai_edit_1_1"):
            raise web.HTTPBadRequest(text=f"Unsupported model: {model_id}")
        if model_id == "vidu_s3_editing" and not self.vidu_ready():
            raise web.HTTPServiceUnavailable(text="Vidu-S3 Editing-Mini engine or bundle not ready.")
        if model_id == "joyai_edit_1_1" and not self.joyai_ready():
            raise web.HTTPServiceUnavailable(text="JoyAI-Video-Edit-1.1 4090 checkpoint not ready.")

        preset_id = fields.get("preset_id", "")
        resolution = fields.get("resolution", "480p")
        if resolution not in EDIT_RESOLUTIONS:
            resolution = "480p"
        res_cfg = EDIT_RESOLUTIONS[resolution]
        prompt = fields.get("prompt", "").strip()
        duration = float(fields.get("duration", "3.0") or "3.0")
        duration = max(1.0, min(10.0, duration))
        seed = int(fields.get("seed", "42") or "42")

        job_id = uuid.uuid4().hex[:12]
        job_dir = self.work_dir / "jobs" / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        in_video = job_dir / "input.mp4"
        out_mp4 = job_dir / "output.mp4"
        prompt_file = job_dir / "prompt.txt"

        preset_dir = (
            (self.presets_dir / preset_id)
            if (self.presets_dir and preset_id and "/" not in preset_id and ".." not in preset_id)
            else None
        )

        if video_bytes:
            in_video.write_bytes(video_bytes)
        elif preset_dir and (preset_dir / "source.mp4").is_file():
            shutil.copy2(preset_dir / "source.mp4", in_video)
        else:
            raise web.HTTPBadRequest(text="Provide either a preset_id or uploaded source video.")

        if not prompt:
            raise web.HTTPBadRequest(text="Provide a non-empty edit prompt.")

        refs_used: list[Path] = []
        if ref1_bytes:
            p1 = job_dir / "ref1.png"
            p1.write_bytes(ref1_bytes)
            refs_used.append(p1)
        elif fields.get("use_preset_refs", "1") == "1" and preset_dir and (preset_dir / "ref1.png").is_file():
            p1 = job_dir / "ref1.png"
            shutil.copy2(preset_dir / "ref1.png", p1)
            refs_used.append(p1)

        if ref2_bytes:
            p2 = job_dir / "ref2.png"
            p2.write_bytes(ref2_bytes)
            refs_used.append(p2)
        elif fields.get("use_preset_refs", "1") == "1" and preset_dir and (preset_dir / "ref2.png").is_file():
            p2 = job_dir / "ref2.png"
            shutil.copy2(preset_dir / "ref2.png", p2)
            refs_used.append(p2)

        final_prompt = (
            _format_vidu_editing_prompt(prompt, min(2, len(refs_used)))
            if model_id == "vidu_s3_editing"
            else prompt
        )
        prompt_file.write_text(final_prompt, encoding="utf-8")

        async with self._lock:
            self.busy = True
            self.active_model = model_id
            try:
                env = dict(os.environ)
                env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
                cudnn_dir = _default_cudnn_lib_dir()
                if cudnn_dir:
                    env["LD_LIBRARY_PATH"] = f"{cudnn_dir}:{env.get('LD_LIBRARY_PATH', '')}"

                if model_id == "vidu_s3_editing":
                    cmd = [
                        str(self.vidu_bin),
                        "--model-root", str(self.vidu_root),
                        "--video", str(in_video),
                        "--prompt-file", str(prompt_file),
                        "--resolution", str(res_cfg["vidu_preset"]),
                        "--duration", f"{duration:.2f}",
                        "--seed", str(seed),
                        "--sage-attention", "all",
                        "--overwrite",
                        "--output", str(out_mp4),
                    ]
                    for rp in refs_used[:2]:
                        cmd.extend(["--reference-image", str(rp)])
                else:
                    dit_p, vae_p, mimo_p, mimo_ckpt_p = _default_joyai_paths()
                    if self.joyai_native_ready():
                        cmd = [
                            str(self.joyai_bin),
                            "--dit-ckpt", str(dit_p),
                            "--vae-dir", str(vae_p),
                            "--mimo-dir", str(mimo_p),
                            "--mimo-ckpt", str(mimo_ckpt_p),
                            "--video", str(in_video),
                            "--prompt-file", str(prompt_file),
                            "--short-side", str(res_cfg["joyai_short"]),
                            "--duration", f"{duration:.2f}",
                            "--seed", str(seed),
                            "--output", str(out_mp4),
                        ]
                    else:
                        cmd = [
                            sys.executable, "-u", str(self.joyai_script),
                            "--dit-ckpt", str(dit_p),
                            "--vae-dir", str(vae_p),
                            "--mimo-dir", str(mimo_p),
                            "--video", str(in_video),
                            "--prompt-file", str(prompt_file),
                            "--short-side", str(res_cfg["joyai_short"]),
                            "--duration", f"{duration:.2f}",
                            "--seed", str(seed),
                            "--output", str(out_mp4),
                        ]
                    if refs_used:
                        cmd.extend(["--reference-image", str(refs_used[0])])

                LOG.info("Running live edit [%s]: %s", model_id, " ".join(cmd))
                proc = await asyncio.create_subprocess_exec(
                    *cmd, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
                )
                stdout_b, stderr_b = await proc.communicate()
                if proc.returncode != 0 or not out_mp4.is_file():
                    err_tail = (stderr_b.decode(errors="ignore") or stdout_b.decode(errors="ignore"))[-800:]
                    raise web.HTTPInternalServerError(text=f"{model_id} failed (rc={proc.returncode}): {err_tail}")

                report_json = out_mp4.with_suffix(".json")
                metrics = json.loads(report_json.read_text(encoding="utf-8")) if report_json.is_file() else {}
                self.last_metrics = metrics
            finally:
                self.busy = False

        return web.json_response({
            "job_id": job_id,
            "model": model_id,
            "resolution": resolution,
            "input_url": f"/api/edit/job/{job_id}/input.mp4",
            "output_url": f"/api/edit/job/{job_id}/output.mp4",
            "ref_urls": [f"/api/edit/job/{job_id}/{p.name}" for p in refs_used],
            "metrics": metrics,
        })

    def register_routes(self, app: web.Application) -> None:
        app.router.add_get("/api/edit/status", self.status)
        app.router.add_post("/api/edit/run", self.run_edit)
        app.router.add_get("/api/edit/asset/{preset_id}/{filename}", self.serve_preset_asset)
        app.router.add_get("/api/edit/job/{job_id}/{filename}", self.serve_job_file)


def main() -> None:
    import argparse
    import loxi_live
    import wearact_live

    parser = argparse.ArgumentParser(description="LocAvatar Live Edit Web Demo (Vidu-S3 Editing-Mini + JoyAI-Video-Edit 1.1)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8894)
    parser.add_argument("--dist", type=Path, default=REPO_ROOT / "apps" / "web" / "dist")
    parser.add_argument("--benchmark-dir", type=Path, default=REPO_ROOT.parent / "official_benchmark")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = web.Application(client_max_size=128 * 1024 * 1024)

    edit_svc = LiveEditService()
    edit_svc.register_routes(app)

    tryon_svc = wearact_live.WearActTryOnService()
    tryon_svc.register_routes(app)
    swap_svc = loxi_live.LoxiSwapService()
    swap_svc.register_routes(app)

    async def index(_req: web.Request) -> web.StreamResponse:
        return web.FileResponse(args.dist / "index.html")

    async def avatar_status(_req: web.Request) -> web.Response:
        return web.json_response({"phase": "idle", "error": None, "languages": ["zh", "en"], "busy": False})

    app.router.add_get("/api/avatar-live/status", avatar_status)
    app.router.add_get("/", index)
    app.router.add_get("/avatar-live.html", index)
    app.router.add_static("/assets", args.dist / "assets")
    bench = args.benchmark_dir
    if bench and bench.is_dir():
        app.router.add_static("/benchmark", bench.resolve(), show_index=True)

    LOG.info(
        "Starting LocAvatar Live Edit Demo on http://%s:%d (vidu_edit=%s, joyai_edit=%s)",
        args.host, args.port, edit_svc.vidu_ready(), edit_svc.joyai_ready(),
    )
    web.run_app(app, host=args.host, port=args.port, access_log_format='%a %t "%r" %s %b')


if __name__ == "__main__":
    main()
