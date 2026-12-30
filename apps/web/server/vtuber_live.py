"""Live VTuber backend bridge for the Vidu-S3-VTuber pure C++/CUDA native engine."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

from aiohttp import web

LOG = logging.getLogger("vtuber-live")

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_STORAGE_ROOT = Path(
    os.environ.get("LOCAVATAR_STORAGE_ROOT", "/mnt/WujieAITeam/private/zgp/locraft/locavatar")
)


def _detect_gpu_arch_tag() -> str | None:
    try:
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


def _default_vtuber_bin() -> Path | None:
    env_bin = os.environ.get("VIDU_VTUBER_BIN", "").strip()
    if env_bin:
        p = Path(env_bin)
        return p if p.is_file() else None
    cands: list[Path] = []
    arch = _detect_gpu_arch_tag()
    if arch:
        cands.append(REPO_ROOT / f"build-{arch}" / "bin" / "vidu_vtuber_generate")
    cands.extend([
        REPO_ROOT / "build-sm89" / "bin" / "vidu_vtuber_generate",
        REPO_ROOT / "build-sm120" / "bin" / "vidu_vtuber_generate",
        REPO_ROOT / "build" / "bin" / "vidu_vtuber_generate",
    ])
    for p in cands:
        if p.is_file():
            return p
    return None


def _default_vtuber_root() -> Path | None:
    env_dir = os.environ.get("VIDU_VTUBER_MODEL_ROOT", "").strip()
    if env_dir:
        p = Path(env_dir)
        return p if (p / "avatar-mini-int4.json").is_file() else None
    for cand in (
        DEFAULT_STORAGE_ROOT / "vidu-s3-vtuber" / "vtuber-int4",
        REPO_ROOT.parent / "models" / "vidu-s3-vtuber" / "vtuber-int4",
    ):
        if (cand / "avatar-mini-int4.json").is_file():
            return cand
    return None


def _default_vtuber_assets_dir() -> Path | None:
    env_dir = os.environ.get("VIDU_VTUBER_ASSETS_DIR", "").strip()
    if env_dir:
        p = Path(env_dir)
        return p if p.is_dir() else None
    for cand in (
        DEFAULT_STORAGE_ROOT / "vidu-s3-vtuber" / "assets",
        REPO_ROOT.parent / "models" / "vidu-s3-vtuber" / "assets",
    ):
        if cand.is_dir():
            return cand
    return None


def _default_vtuber_bench_dir() -> Path:
    env_dir = os.environ.get("VIDU_VTUBER_BENCH_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return DEFAULT_STORAGE_ROOT / "vtuber_official_compare"


def _default_ld_library_path() -> str:
    parts: list[str] = []
    venv_lib = Path(sys.executable).resolve().parent.parent / "lib"
    for p in sorted(venv_lib.glob("python*/site-packages/nvidia/*/lib")):
        if p.is_dir():
            parts.append(str(p))
    cur = os.environ.get("LD_LIBRARY_PATH", "")
    if cur:
        parts.append(cur)
    return ":".join(parts)


# Official DiffSynth-Studio/Vidu-S3-VTuber 10 complete input/output cases
OFFICIAL_PRESETS: list[dict[str, Any]] = [
    {
        "id": "ex1_char1_anime",
        "group": "example_1",
        "group_zh": "官方示例 1 · 1:1 肖像动捕",
        "group_en": "Official Example 1 · 1:1 Portrait",
        "title_zh": "粉发二次元少女（官方 Prompt）",
        "title_en": "Pastel-Pink 2D Anime Girl (Official)",
        "pose_rel": "example_1/pose_video.mp4",
        "image_rel": "example_1/image_1.webp",
        "official_rel": "outputs/example_1/video_1.mp4",
        "default_duration": 10.0,
        "prompt": (
            "# Multimodal Input Description\nNone\n\n"
            "# Visual Style\nFlat 2D cel-shaded anime illustration with clean vector-like line work, soft even pastel lighting, and a calm, dreamy pop-art atmosphere.\n\n"
            "# Static Description\n<Subject1>: A young woman with long, wavy pastel-pink hair swept voluminously to her left side, bright turquoise-blue eyes, thin mauve-pink eyebrows, fair skin, a small cyan five-pointed star mark on her left cheek just below the eye, soft rose-pink lips, and a light blue-and-white horizontal-striped top visible only at her shoulder.\n"
            "<Scene1>: A minimal flat pale-lavender backdrop with a soft, blurred warm cream glow in the lower-right corner, containing no props or furnishings.\n\n"
            "# Retention Analysis\nNone\n\n"
            "# Shot Overview\nIn a single steady close-up, <Subject1> against <Scene1> comes to life from her still portrait: she blinks, tilts her head, gives one brief relaxed hand wave, and settles back into a soft closed-lip smile.\n\n"
            "# Dynamic Description\nThe camera holds a steady close-up bust shot of centered against the flat lavender field of, preserving the opening portrait's slight three-quarter angle. Releasing her still opening pose, blinks once slowly, and her long pink hair sways with a soft delayed follow-through as loose strands drift across her shoulder. Her head tilts a few degrees toward her right while her bright blue eyes lift to meet the lens, warming into a playful, affectionate expression. Her lightly parted lips ease together into a relaxed, closed-mouth smile and stay gently sealed through this silent segment, her cheeks rising softly. Her striped top's shoulder line rises and falls with calm breathing, and stray hairs keep fluttering faintly. The warm cream glow at the lower right of the backdrop remains constant, and the framing never cuts or zooms. Finally, she settles back toward her original angle, smile softening and eyes half-lidded in quiet contentment as the shot closes.\n\n"
            "# Frame Overlays\nThe frame remains clean throughout, with no subtitles, watermarks, or graphic overlays."
        ),
    },
    {
        "id": "ex1_char2_cyberpunk",
        "group": "example_1",
        "group_zh": "官方示例 1 · 1:1 肖像动捕",
        "group_en": "Official Example 1 · 1:1 Portrait",
        "title_zh": "赛博朋克霓虹少女",
        "title_en": "Cyberpunk Neon Visor Girl",
        "pose_rel": "example_1/pose_video.mp4",
        "image_rel": "example_1/image_2.webp",
        "official_rel": "outputs/example_1/video_2.mp4",
        "default_duration": 10.0,
        "prompt": (
            "# Visual Style\nCinematic stylized 3D cyberpunk portrait with crisp neon cyan and magenta rim lighting and shallow depth of field.\n\n"
            "# Static Description\n<Subject1>: A young cyberpunk woman with messy silver-white short hair, glowing electric-blue visor goggles resting on her forehead, dark over-ear headphones, subtle cybernetic circuit markings on her cheeks, and a glossy black tactical leather collar jacket.\n"
            "<Scene1>: A blurred futuristic neon-lit night city backdrop bathed in deep indigo, cyan, and violet bokeh lights.\n\n"
            "# Shot Overview\nIn a steady close-up, <Subject1> comes alive following the driving pose motion naturally with expressive blinking, head turns, hand gestures, and subtle lip motion while keeping her glowing visor, cybernetic markings, and neon background consistent."
        ),
    },
    {
        "id": "ex1_char3_elf",
        "group": "example_1",
        "group_zh": "官方示例 1 · 1:1 肖像动捕",
        "group_en": "Official Example 1 · 1:1 Portrait",
        "title_zh": "森林银发精灵少女",
        "title_en": "Silver-Haired Forest Elf",
        "pose_rel": "example_1/pose_video.mp4",
        "image_rel": "example_1/image_3.webp",
        "official_rel": "outputs/example_1/video_3.mp4",
        "default_duration": 10.0,
        "prompt": (
            "# Visual Style\nPhotorealistic high-fantasy portrait photography with warm sunlit woodland bokeh and delicate natural skin and hair texture.\n\n"
            "# Static Description\n<Subject1>: An ethereal young elf maiden with long flowing silver-white hair, pointed elven ears, luminous emerald-green eyes, a delicate green laurel leaf wreath woven into her hair, and an ornate forest-green embroidered cloak with gold trim.\n"
            "<Scene1>: A softly blurred sunlit ancient forest background dappled with warm golden light and green foliage.\n\n"
            "# Shot Overview\nIn a steady close-up, <Subject1> naturally mirrors every head tilt, blink, smile, and hand gesture from the driving motion while her silver hair sways gently and the sunlit forest background remains stable."
        ),
    },
    {
        "id": "ex1_char4_glasses",
        "group": "example_1",
        "group_zh": "官方示例 1 · 1:1 肖像动捕",
        "group_en": "Official Example 1 · 1:1 Portrait",
        "title_zh": "暖阳眼镜写实女孩",
        "title_en": "Golden-Hour Glasses Portrait",
        "pose_rel": "example_1/pose_video.mp4",
        "image_rel": "example_1/image_4.webp",
        "official_rel": "outputs/example_1/video_4.mp4",
        "default_duration": 10.0,
        "prompt": (
            "# Visual Style\nNatural cinematic golden-hour portrait photography with warm amber backlighting, crisp skin texture, and soft creamy street bokeh.\n\n"
            "# Static Description\n<Subject1>: A young East Asian woman with wavy chestnut-brown shoulder-length hair catching golden sunlight, thin gold-rimmed round glasses, warm natural makeup, and a tailored beige trench coat.\n"
            "<Scene1>: A softly blurred outdoor urban backdrop bathed in warm late-afternoon golden-hour sunlight.\n\n"
            "# Shot Overview\nIn a steady close-up, <Subject1> responds naturally to the driving pose video with lifelike blinking, head tilts, hand movements, and relaxed facial expressions while keeping her glasses, hair, and warm golden lighting consistent."
        ),
    },
    {
        "id": "ex2_char1_hanfu",
        "group": "example_2",
        "group_zh": "官方示例 2 · 9:16 全身舞蹈动捕",
        "group_en": "Official Example 2 · 9:16 Full-Body Dance",
        "title_zh": "青绿汉服古风舞者",
        "title_en": "Mint-Green Hanfu Dancer",
        "pose_rel": "example_2/pose_video.mp4",
        "image_rel": "example_2/image_1.webp",
        "official_rel": "outputs/example_2/video_1.mp4",
        "default_duration": 15.0,
        "prompt": (
            "# Visual Style\nNatural indoor full-body real-time camera video with clean even lighting and smooth fabric physics.\n\n"
            "# Static Description\n<Subject1>: A young East Asian woman with long straight black hair styled in a traditional half-up bun with a delicate hairpin, wearing a flowing pale mint-green wide-sleeved Hanfu dress cinched with a turquoise waist sash and soft white shoes.\n"
            "<Scene1>: A clean modern minimalist room with warm wooden wall paneling on the left, cream built-in cabinets on the right, and a polished beige tile floor.\n\n"
            "# Shot Overview\nIn a steady full-body vertical shot, <Subject1> performs energetic synchronized dance and arm movements matching the driving pose video while her wide mint-green Hanfu sleeves and skirt flow gracefully and the indoor room stays completely static."
        ),
    },
    {
        "id": "ex2_char2_techwear",
        "group": "example_2",
        "group_zh": "官方示例 2 · 9:16 全身舞蹈动捕",
        "group_en": "Official Example 2 · 9:16 Full-Body Dance",
        "title_zh": "赛博机能白发舞者",
        "title_en": "Cyberpunk Techwear Dancer",
        "pose_rel": "example_2/pose_video.mp4",
        "image_rel": "example_2/image_2.webp",
        "official_rel": "outputs/example_2/video_2.mp4",
        "default_duration": 15.0,
        "prompt": (
            "# Visual Style\nNatural indoor full-body video with sharp futuristic streetwear details and crisp studio lighting.\n\n"
            "# Static Description\n<Subject1>: A cyberpunk young woman with a silver-white bob haircut, glowing blue temple accents, a layered black tactical techwear jacket with straps and buckles, black cargo shorts, sleek cybernetic panel lines along her legs, and chunky black lace-up combat boots.\n"
            "<Scene1>: A clean modern minimalist room with warm wooden wall paneling on the left, cream built-in cabinets on the right, and a polished beige tile floor.\n\n"
            "# Shot Overview\nIn a steady full-body vertical shot, <Subject1> mirrors the driving dance choreography accurately with crisp arm, torso, and footwork motion while keeping her techwear outfit, cybernetic details, and indoor background completely steady."
        ),
    },
    {
        "id": "ex2_char3_princess",
        "group": "example_2",
        "group_zh": "官方示例 2 · 9:16 全身舞蹈动捕",
        "group_en": "Official Example 2 · 9:16 Full-Body Dance",
        "title_zh": "红发蕾丝长裙公主",
        "title_en": "Red-Haired Ballgown Princess",
        "pose_rel": "example_2/pose_video.mp4",
        "image_rel": "example_2/image_3.webp",
        "official_rel": "outputs/example_2/video_3.mp4",
        "default_duration": 15.0,
        "prompt": (
            "# Visual Style\nNatural indoor full-body video with soft warm lighting and graceful flowing gown motion.\n\n"
            "# Static Description\n<Subject1>: A young princess with long wavy auburn-red hair, bangs, a small golden crown tiara, wearing an ornate floor-length blush-pink tulle and lace long-sleeve ballgown.\n"
            "<Scene1>: A clean modern minimalist room with warm wooden wall paneling on the left, cream built-in cabinets on the right, and a polished beige tile floor.\n\n"
            "# Shot Overview\nIn a steady full-body vertical shot, <Subject1> performs the driving dance movements smoothly while her blush-pink lace ballgown sways naturally and the minimalist room remains completely unchanged."
        ),
    },
    {
        "id": "ex2_char4_elf",
        "group": "example_2",
        "group_zh": "官方示例 2 · 9:16 全身舞蹈动捕",
        "group_en": "Official Example 2 · 9:16 Full-Body Dance",
        "title_zh": "森系暗绿斗篷精灵",
        "title_en": "Forest Ranger Elf Dancer",
        "pose_rel": "example_2/pose_video.mp4",
        "image_rel": "example_2/image_4.webp",
        "official_rel": "outputs/example_2/video_4.mp4",
        "default_duration": 15.0,
        "prompt": (
            "# Visual Style\nNatural indoor full-body video with detailed fantasy fabric texture and smooth cloth dynamics.\n\n"
            "# Static Description\n<Subject1>: A silver-haired forest elf woman with long flowing hair and pointed ears, wearing a layered dark olive-green tattered woodland cloak and tunic cinched with a leather belt, paired with tall brown lace-up leather boots.\n"
            "<Scene1>: A clean modern minimalist room with warm wooden wall paneling on the left, cream built-in cabinets on the right, and a polished beige tile floor.\n\n"
            "# Shot Overview\nIn a steady full-body vertical shot, <Subject1> follows every dance pose and body movement from the driving video while her green woodland cloak and silver hair move dynamically and the background stays steady."
        ),
    },
    {
        "id": "ex2_char5_trench",
        "group": "example_2",
        "group_zh": "官方示例 2 · 9:16 全身舞蹈动捕",
        "group_en": "Official Example 2 · 9:16 Full-Body Dance",
        "title_zh": "卡其风衣都市时尚",
        "title_en": "Beige Trench Coat Dancer",
        "pose_rel": "example_2/pose_video.mp4",
        "image_rel": "example_2/image_5.webp",
        "official_rel": "outputs/example_2/video_5.mp4",
        "default_duration": 15.0,
        "prompt": (
            "# Visual Style\nNatural indoor full-body fashion video with crisp tailoring details and clean lighting.\n\n"
            "# Static Description\n<Subject1>: A stylish young woman with long wavy brown hair wearing a classic belted khaki-beige double-breasted knee-length trench coat and nude pointed-toe heels.\n"
            "<Scene1>: A clean modern minimalist room with warm wooden wall paneling on the left, cream built-in cabinets on the right, and a polished beige tile floor.\n\n"
            "# Shot Overview\nIn a steady full-body vertical shot, <Subject1> dances naturally matching the driving pose video with crisp arm and leg motion while her belted trench coat flows smoothly and the room stays completely static."
        ),
    },
    {
        "id": "ex2_char6_uniform",
        "group": "example_2",
        "group_zh": "官方示例 2 · 9:16 全身舞蹈动捕",
        "group_en": "Official Example 2 · 9:16 Full-Body Dance",
        "title_zh": "藏蓝制服机长造型",
        "title_en": "Navy Aviation Uniform Dancer",
        "pose_rel": "example_2/pose_video.mp4",
        "image_rel": "example_2/image_6.webp",
        "official_rel": "outputs/example_2/video_6.mp4",
        "default_duration": 15.0,
        "prompt": (
            "# Visual Style\nNatural indoor full-body video with sharp tailored uniform details and clean studio lighting.\n\n"
            "# Static Description\n<Subject1>: A young woman with dark hair in a neat high ponytail wearing a crisp tailored navy-blue aviation officer uniform jacket with gold shoulder trim, chest emblem, white collared shirt and tie, belted waist, matching navy trousers, and black shoes.\n"
            "<Scene1>: A clean modern minimalist room with warm wooden wall paneling on the left, cream built-in cabinets on the right, and a polished beige tile floor.\n\n"
            "# Shot Overview\nIn a steady full-body vertical shot, <Subject1> performs the driving dance choreography accurately with sharp arm and posture motion while keeping her navy uniform and the indoor room completely steady."
        ),
    },
]


class ViduVTuberService:
    """Manages official VTuber presets and live pure C++/CUDA Vidu-S3-VTuber generation."""

    def __init__(self) -> None:
        self.work_dir = DEFAULT_STORAGE_ROOT / "web_vtuber_jobs"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        (self.work_dir / "jobs").mkdir(exist_ok=True)
        self._lock = asyncio.Lock()
        self.busy = False
        self.last_metrics: dict[str, Any] | None = None

    def _paths(self) -> tuple[Path | None, Path | None, Path | None, Path]:
        return (
            _default_vtuber_bin(),
            _default_vtuber_root(),
            _default_vtuber_assets_dir(),
            _default_vtuber_bench_dir(),
        )

    def is_ready(self) -> bool:
        bin_p, root_p, _, _ = self._paths()
        return bool(bin_p and root_p)

    def list_presets(self) -> list[dict[str, Any]]:
        _, _, assets_dir, bench_dir = self._paths()
        out: list[dict[str, Any]] = []
        for p in OFFICIAL_PRESETS:
            item = dict(p)
            cid = p["id"]
            if assets_dir:
                item["image_url"] = f"/api/vtuber/asset/{p['image_rel']}" if (assets_dir / p["image_rel"]).is_file() else ""
                item["pose_url"] = f"/api/vtuber/asset/{p['pose_rel']}" if (assets_dir / p["pose_rel"]).is_file() else ""
                item["official_url"] = f"/api/vtuber/asset/{p['official_rel']}" if (assets_dir / p["official_rel"]).is_file() else ""
            else:
                item["image_url"] = ""
                item["pose_url"] = ""
                item["official_url"] = ""

            cached_outputs: dict[str, str] = {}
            cached_metrics: dict[str, Any] = {}
            for mode_key, fname in (("fast_1x", f"{cid}_1x.mp4"), ("highres_2x", f"{cid}_2x.mp4")):
                mp4_p = bench_dir / "outputs" / fname
                json_p = mp4_p.with_suffix(".json")
                if mp4_p.is_file():
                    cached_outputs[mode_key] = f"/api/vtuber/bench/outputs/{fname}"
                if json_p.is_file():
                    try:
                        cached_metrics[mode_key] = json.loads(json_p.read_text(encoding="utf-8"))
                    except Exception:
                        pass
            item["cached_outputs"] = cached_outputs
            item["cached_metrics"] = cached_metrics
            out.append(item)
        return out

    async def status(self, _request: web.Request) -> web.Response:
        _, _, _, bench_dir = self._paths()
        report_url = "/benchmark/vtuber_official_compare/index.html" if (bench_dir / "index.html").is_file() else ""
        return web.json_response({
            "available": self.is_ready(),
            "busy": self.busy,
            "engine_name": "Vidu-S3-VTuber (C++/CUDA INT4 + SageAttention)",
            "upstream_url": "https://www.modelscope.ai/models/DiffSynth-Studio/Vidu-S3-VTuber",
            "compare_report_url": report_url,
            "modes": [
                {"id": "fast_1x", "label_zh": "1× 极速实时流式 (LightVAE)", "label_en": "1× Fast Streaming (LightVAE)"},
                {"id": "highres_2x", "label_zh": "2× 高清精修 (Refiner)", "label_en": "2× High-Res (Refiner)"},
            ],
            "presets": self.list_presets(),
            "last_metrics": self.last_metrics,
        })

    async def serve_asset(self, request: web.Request) -> web.StreamResponse:
        _, _, assets_dir, _ = self._paths()
        if not assets_dir:
            raise web.HTTPNotFound()
        rel = request.match_info["rel"]
        target = (assets_dir / rel).resolve()
        if not str(target).startswith(str(assets_dir.resolve())) or not target.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(target)

    async def serve_bench(self, request: web.Request) -> web.StreamResponse:
        _, _, _, bench_dir = self._paths()
        rel = request.match_info["rel"]
        target = (bench_dir / rel).resolve()
        if not str(target).startswith(str(bench_dir.resolve())) or not target.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(target)

    async def serve_job(self, request: web.Request) -> web.StreamResponse:
        job_id = request.match_info["job_id"]
        fname = request.match_info["filename"]
        if not job_id.isalnum() or "/" in fname or ".." in fname:
            raise web.HTTPBadRequest()
        target = self.work_dir / "jobs" / job_id / fname
        if not target.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(target)

    async def run_vtuber(self, request: web.Request) -> web.Response:
        bin_p, root_p, assets_dir, _ = self._paths()
        if not bin_p or not root_p:
            raise web.HTTPServiceUnavailable(text="Vidu-S3-VTuber native engine or model bundle not ready")

        reader = await request.multipart()
        fields: dict[str, str] = {}
        image_bytes: bytes | None = None
        image_ext = ".png"
        pose_bytes: bytes | None = None
        audio_bytes: bytes | None = None

        while True:
            part = await reader.next()
            if part is None:
                break
            name = part.name or ""
            if name == "image":
                image_bytes = await part.read(decode=False)
                if part.filename and Path(part.filename).suffix:
                    image_ext = Path(part.filename).suffix.lower()
            elif name == "pose_video":
                pose_bytes = await part.read(decode=False)
            elif name == "audio":
                audio_bytes = await part.read(decode=False)
            else:
                fields[name] = (await part.text()).strip()

        preset_id = fields.get("preset_id", OFFICIAL_PRESETS[0]["id"])
        preset = next((p for p in OFFICIAL_PRESETS if p["id"] == preset_id), OFFICIAL_PRESETS[0])
        mode = fields.get("mode", "fast_1x")
        audio_driven = fields.get("audio_driven", "0") == "1"
        duration = max(1.0, min(66.0, float(fields.get("duration", str(preset.get("default_duration", 10.0))) or 10.0)))
        seed = int(fields.get("seed", "42") or 42)
        prompt = fields.get("prompt", "").strip() or preset["prompt"]

        job_id = uuid.uuid4().hex[:12]
        job_dir = self.work_dir / "jobs" / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        in_image = job_dir / f"character{image_ext}"
        if image_bytes:
            in_image.write_bytes(image_bytes)
        elif assets_dir and (assets_dir / preset["image_rel"]).is_file():
            shutil.copy2(assets_dir / preset["image_rel"], in_image)
        else:
            raise web.HTTPBadRequest(text="Missing character portrait image")

        in_pose = job_dir / "pose.mp4"
        if pose_bytes:
            in_pose.write_bytes(pose_bytes)
        elif assets_dir and (assets_dir / preset["pose_rel"]).is_file():
            shutil.copy2(assets_dir / preset["pose_rel"], in_pose)
        else:
            raise web.HTTPBadRequest(text="Missing driving pose video")

        in_audio: Path | None = None
        if audio_bytes:
            in_audio = job_dir / "audio.wav"
            in_audio.write_bytes(audio_bytes)

        prompt_file = job_dir / "prompt.txt"
        prompt_file.write_text(prompt, encoding="utf-8")
        out_mp4 = job_dir / "output.mp4"

        async with self._lock:
            self.busy = True
            try:
                env = dict(os.environ)
                env["LD_LIBRARY_PATH"] = _default_ld_library_path()
                cmd = [
                    str(bin_p),
                    "--model-root", str(root_p),
                    "--image", str(in_image),
                    "--pose-video", str(in_pose),
                    "--prompt-file", str(prompt_file),
                    "--duration", f"{duration:.1f}",
                    "--seed", str(seed),
                    "--sage-attention", "all",
                    "--overwrite",
                    "--output", str(out_mp4),
                ]
                if mode == "highres_2x":
                    cmd.append("--use-refiner")
                if in_audio is not None:
                    cmd.extend(["--audio", str(in_audio)])
                elif audio_driven:
                    cmd.append("--use-pose-audio")

                LOG.info("Running Live VTuber [%s/%s]: %s", preset_id, mode, " ".join(cmd))
                proc = await asyncio.create_subprocess_exec(
                    *cmd, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
                )
                stdout_b, stderr_b = await proc.communicate()
                if proc.returncode != 0 or not out_mp4.is_file():
                    tail = (stderr_b.decode(errors="ignore") or stdout_b.decode(errors="ignore"))[-800:]
                    raise web.HTTPInternalServerError(text=f"vidu_vtuber_generate failed (rc={proc.returncode}): {tail}")

                rep = out_mp4.with_suffix(".json")
                metrics = json.loads(rep.read_text(encoding="utf-8")) if rep.is_file() else {}
                self.last_metrics = metrics
            finally:
                self.busy = False

        return web.json_response({
            "job_id": job_id,
            "mode": mode,
            "image_url": f"/api/vtuber/job/{job_id}/{in_image.name}",
            "pose_url": f"/api/vtuber/job/{job_id}/pose.mp4",
            "output_url": f"/api/vtuber/job/{job_id}/output.mp4",
            "metrics": metrics,
        })

    def register_routes(self, app: web.Application) -> None:
        app.router.add_get("/api/vtuber/status", self.status)
        app.router.add_post("/api/vtuber/run", self.run_vtuber)
        app.router.add_get("/api/vtuber/asset/{rel:.+}", self.serve_asset)
        app.router.add_get("/api/vtuber/bench/{rel:.+}", self.serve_bench)
        app.router.add_get("/api/vtuber/job/{job_id}/{filename}", self.serve_job)


def main() -> None:
    import argparse
    import loxi_live
    import wearact_live

    parser = argparse.ArgumentParser(description="LocAvatar Live VTuber Web Demo (Vidu-S3-VTuber C++/CUDA)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8894)
    parser.add_argument("--dist", type=Path, default=REPO_ROOT / "apps" / "web" / "dist")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = web.Application(client_max_size=128 * 1024 * 1024)

    vtuber_svc = ViduVTuberService()
    vtuber_svc.register_routes(app)
    wearact_live.WearActTryOnService().register_routes(app)
    loxi_live.LoxiSwapService().register_routes(app)

    async def index(_request: web.Request) -> web.StreamResponse:
        return web.FileResponse(args.dist / "index.html")

    app.router.add_get("/", index)
    app.router.add_get("/avatar-live.html", index)
    if (args.dist / "assets").is_dir():
        app.router.add_static("/assets", args.dist / "assets")
    bench_dir = _default_vtuber_bench_dir()
    assets_dir = _default_vtuber_assets_dir()
    if assets_dir and assets_dir.is_dir():
        app.router.add_static("/benchmark/vtuber_official_compare/assets", assets_dir)
    if bench_dir.is_dir():
        app.router.add_static("/benchmark/vtuber_official_compare", bench_dir)

    LOG.info("Starting LocAvatar Live VTuber Demo on http://%s:%d (ready=%s)", args.host, args.port, vtuber_svc.is_ready())
    web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
