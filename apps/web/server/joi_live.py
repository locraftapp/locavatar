"""Joi C1-Avatar Turbo Web Demo backend bridge for LocAvatar.

Supports zero-GPU browsing of all official joi.qq.com showcase presets (reference portrait,
driving audio, motion prompts from docs/prompts.md, and official joi.qq.com output clips),
real-time asset/weight readiness inspection, and on-demand RTX 4090 / RTX 5090 generation
via the isolated Python 3.11 Joi Turbo runtime (/root/venvs/joi_turbo).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

from aiohttp import web

LOG = logging.getLogger("joi-live")

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_STORAGE_ROOT = Path(
    os.environ.get("LOCAVATAR_STORAGE_ROOT", "/mnt/WujieAITeam/private/zgp/locraft/locavatar")
)
DEFAULT_JOI_BASE = DEFAULT_STORAGE_ROOT / "Joi-C1-Avatar"

# Curated quick motion prompts from Tencent/Joi-C1-Avatar/docs/prompts.md (verified across 151 runs)
QUICK_PROMPTS: list[dict[str, str]] = [
    {
        "id": "natural_talk",
        "label_zh": "自然讲解 · 点头手势",
        "label_en": "Natural Talk & Gestures",
        "prompt": "She nods earnestly while speaking, gesturing with both hands in front of her chest to explain, raising her index finger when emphasizing a key point.",
    },
    {
        "id": "happy_wave",
        "label_zh": "开心挥手 · 灿烂大笑",
        "label_en": "Happy Wave & Smile",
        "prompt": "She waves happily at the camera with a bright smile, her eyes crinkling into crescents.",
    },
    {
        "id": "double_heart",
        "label_zh": "边说边比心 · 粉色爱心",
        "label_en": "Double Heart & Pink Hearts",
        "prompt": "She raises both hands to form a heart in front of her chest, tilts her head with a sweet smile, and small pink hearts float around her.",
    },
    {
        "id": "peace_wink",
        "label_zh": "比耶眨眼 · 甜美微笑",
        "label_en": "Peace Sign & Wink",
        "prompt": "She happily raises a hand in a peace sign, tilts her head with a playful wink, and flashes a sweet smile.",
    },
    {
        "id": "cherry_petals",
        "label_zh": "樱花雨 · 伸手接花瓣",
        "label_en": "Cherry Blossom Rain",
        "prompt": "Pink-and-white cherry blossom petals drift slowly down across the frame as she reaches out to catch them, looking up in delight with soft sparkles glowing around her.",
    },
    {
        "id": "cat_ears",
        "label_zh": "猫耳贴纸 · 歪头眨眼",
        "label_en": "Cat Ears & Stickers",
        "prompt": "A pair of cute cat ears pops up on top of her head with pink heart stickers appearing on her cheeks; she gives a playful meow, tilts her head, and winks.",
    },
    {
        "id": "breathing_idle",
        "label_zh": "桌面陪伴 · 自然呼吸",
        "label_en": "Companion Breathing Idle",
        "prompt": "She keeps a subtle natural breathing rhythm, blinking occasionally and looking gently toward the camera.",
    },
]

# Official joi.qq.com showcase presets (extracted opening frame + 8s driving audio + official reference clip)
OFFICIAL_PRESETS: list[dict[str, Any]] = [
    {
        "id": "joi_shenlubai_room0",
        "group": "portrait_vertical",
        "group_zh": "实拍竖屏 · 实时长镜头",
        "group_en": "Photorealistic Vertical · Long Shot",
        "title_zh": "01 沈露白 · 客厅实时长镜头",
        "title_en": "01 Shenlubai · Real-time Room Shot",
        "aspect": "9:16",
        "official_res": "720×1280",
        "image_rel": "inputs/joi_shenlubai_room0_720p_frame0.png",
        "audio_rel": "inputs/joi_shenlubai_room0_720p_8s.wav",
        "official_rel": "joi_shenlubai_room0_720p.mp4",
        "source_url": "https://joi.qq.com/assets/demos/joi_shenlubai_room0_720p.mp4",
        "prompt": "She rests her cheek gently on one hand, speaks warmly to the camera with natural facial expressions, subtle head tilts, and occasional blinks.",
    },
    {
        "id": "joi_shenlubai_heart_turn",
        "group": "portrait_vertical",
        "group_zh": "实拍竖屏 · 动作指令",
        "group_en": "Photorealistic Vertical · Motion Prompt",
        "title_zh": "02 沈露白 · 指令比心 / 互动",
        "title_en": "02 Shenlubai · Double Heart & Interaction",
        "aspect": "9:16",
        "official_res": "720×1280",
        "image_rel": "inputs/joi_shenlubai_heart_turn_720p_frame0.png",
        "audio_rel": "inputs/joi_shenlubai_heart_turn_720p_8s.wav",
        "official_rel": "joi_shenlubai_heart_turn_720p.mp4",
        "source_url": "https://joi.qq.com/assets/demos/joi_shenlubai_heart_turn_720p.mp4",
        "prompt": "She raises both hands to form a heart in front of her chest, tilts her head with a sweet smile, and speaks expressively toward the camera.",
    },
    {
        "id": "joi_avatar1_q",
        "group": "stylized_3d",
        "group_zh": "3D 卡通 · Q 版助手",
        "group_en": "3D Stylized · Q-Avatar",
        "title_zh": "03 Q 版 3D 助手形象（W4A8）",
        "title_en": "03 3D Q-Style Assistant (W4A8)",
        "aspect": "1:1",
        "official_res": "480×480",
        "image_rel": "inputs/joi_avatar1_q_w4a8_v2_frame0.png",
        "audio_rel": "inputs/joi_avatar1_q_w4a8_v2_8s.wav",
        "official_rel": "joi_avatar1_q_w4a8_v2.mp4",
        "source_url": "https://joi.qq.com/assets/demos/joi_avatar1_q_w4a8_v2.mp4",
        "prompt": "The 3D cartoon assistant speaks cheerfully to the camera, blinking her big expressive eyes, smiling warmly and nodding along with her speech.",
    },
    {
        "id": "joi_se151_stage",
        "group": "showcase_1080p",
        "group_zh": "舞台演出 · 丰富手势",
        "group_en": "Stage Performance · Expressive Hands",
        "title_zh": "04 红裙舞台演说（Stage Performance）",
        "title_en": "04 Stage Performance (Red Dress)",
        "aspect": "1:1",
        "official_res": "1080×1080",
        "image_rel": "inputs/joi_se151_stage_w4a8_1080p_frame0.png",
        "audio_rel": "inputs/joi_se151_stage_w4a8_1080p_8s.wav",
        "official_rel": "joi_se151_stage_w4a8_1080p.mp4",
        "source_url": "https://joi.qq.com/assets/demos/joi_se151_stage_w4a8_1080p.mp4",
        "prompt": "Under warm stage spotlights, she performs expressively while speaking, gesturing dramatically with both hands and maintaining confident eye contact.",
    },
    {
        "id": "joi_se149_museum",
        "group": "showcase_1080p",
        "group_zh": "写实男声 · 博物馆讲解",
        "group_en": "Photorealistic Male · Museum Guide",
        "title_zh": "05 博物馆讲解员（Museum Guide）",
        "title_en": "05 Museum Guide (Male Speaker)",
        "aspect": "1:1",
        "official_res": "1080×1080",
        "image_rel": "inputs/joi_se149_museum_w4a8_1080p_frame0.png",
        "audio_rel": "inputs/joi_se149_museum_w4a8_1080p_8s.wav",
        "official_rel": "joi_se149_museum_w4a8_1080p.mp4",
        "source_url": "https://joi.qq.com/assets/demos/joi_se149_museum_w4a8_1080p.mp4",
        "prompt": "In the dimly lit museum gallery, he speaks passionately as a curator, using natural hand gestures and nodding earnestly while explaining.",
    },
    {
        "id": "joi_se150_anime",
        "group": "showcase_1080p",
        "group_zh": "二次元动画 · 工坊讲解",
        "group_en": "2D Anime · Workshop",
        "title_zh": "06 二次元工坊匠人（Anime Workshop）",
        "title_en": "06 Anime Workshop Character",
        "aspect": "1:1",
        "official_res": "1080×1080",
        "image_rel": "inputs/joi_se150_anime_w4a8_1080p_frame0.png",
        "audio_rel": "inputs/joi_se150_anime_w4a8_1080p_8s.wav",
        "official_rel": "joi_se150_anime_w4a8_1080p.mp4",
        "source_url": "https://joi.qq.com/assets/demos/joi_se150_anime_w4a8_1080p.mp4",
        "prompt": "The anime craftsman looks up from the workbench toward the camera, speaking with lively expressions and natural upper-body movement.",
    },
    # Official joi.qq.com/#tiers cases (with Official 4090 540p & Official 5090 720p paired clips)
    {
        "id": "G_emotion_01",
        "source_kind": "tiers",
        "group": "tiers_real",
        "group_zh": "多档写实 16:9 · 英文对白",
        "group_en": "Multi-Tier 16:9 · Expressive Speech",
        "title_zh": "07 情绪表达 · 细腻微表情 (16:9)",
        "title_en": "07 Expressive Close-Up (16:9)",
        "aspect": "16:9",
        "official_res": "960×528 / 1280×720",
        "image_rel": "inputs/G_emotion_01_frame0.png",
        "audio_rel": "inputs/G_emotion_01.wav",
        "official_rel": "official/G_emotion_01_r4090.mp4",
        "official_720_rel": "official/G_emotion_01_r5090.mp4",
        "source_url": "https://joi.qq.com/#tiers",
        "prompt": "Wearing studio headphones in front of a microphone, she speaks expressively with subtle micro-expressions, natural eye contact, and gentle hand gestures.",
    },
    {
        "id": "G_singing_06",
        "source_kind": "tiers",
        "group": "tiers_real",
        "group_zh": "多档写实 16:9 · 舞台歌唱",
        "group_en": "Multi-Tier 16:9 · Stage Singing",
        "title_zh": "08 歌唱舞台 · 节拍口型 (16:9)",
        "title_en": "08 Live Stage Singing (16:9)",
        "aspect": "16:9",
        "official_res": "960×528 / 1280×720",
        "image_rel": "inputs/G_singing_06_frame0.png",
        "audio_rel": "inputs/G_singing_06.wav",
        "official_rel": "official/G_singing_06_r4090.mp4",
        "official_720_rel": "official/G_singing_06_r5090.mp4",
        "source_url": "https://joi.qq.com/#tiers",
        "prompt": "He sings expressively on stage with rhythmic head nods, a warm bright smile, and natural lip movements matching the beat.",
    },
    {
        "id": "G_open_film_06",
        "source_kind": "tiers",
        "group": "tiers_real",
        "group_zh": "多档写实 16:9 · 电影特写",
        "group_en": "Multi-Tier 16:9 · Cinematic Film",
        "title_zh": "09 电影对白 · 光影质感 (16:9)",
        "title_en": "09 Cinematic Dialogue (16:9)",
        "aspect": "16:9",
        "official_res": "960×528 / 1280×720",
        "image_rel": "inputs/G_open_film_06_frame0.png",
        "audio_rel": "inputs/G_open_film_06.wav",
        "official_rel": "official/G_open_film_06_r4090.mp4",
        "official_720_rel": "official/G_open_film_06_r5090.mp4",
        "source_url": "https://joi.qq.com/#tiers",
        "prompt": "In dramatic cinematic lighting, the older man speaks earnestly with nuanced facial expressions, furrowed brows, and intense, steady gaze.",
    },
    {
        "id": "hanfu_02_star_eyes",
        "source_kind": "tiers",
        "group": "tiers_stylized",
        "group_zh": "多档 1:1 · 3D 动作特效",
        "group_en": "Multi-Tier 1:1 · 3D VFX",
        "title_zh": "10 汉服星星眼 · 捧脸惊叹 (1:1)",
        "title_en": "10 Star Eyes · Hanfu (1:1)",
        "aspect": "1:1",
        "official_res": "528×528 / 720×720",
        "image_rel": "inputs/hanfu_02_star_eyes_frame0.png",
        "audio_rel": "inputs/hanfu_02_star_eyes.wav",
        "official_rel": "official/hanfu_02_star_eyes_r4090.mp4",
        "official_720_rel": "official/hanfu_02_star_eyes_r5090.mp4",
        "source_url": "https://joi.qq.com/#tiers",
        "prompt": "Seeing something she loves, her eyes turn into bright sparkling stars as she cups both cheeks and exclaims in excitement.",
    },
    {
        "id": "catgirl_01_devil",
        "source_kind": "tiers",
        "group": "tiers_stylized",
        "group_zh": "多档 1:1 · 二次元特效",
        "group_en": "Multi-Tier 1:1 · Anime VFX",
        "title_zh": "11 猫娘小恶魔角 · 蝙蝠翅膀 (1:1)",
        "title_en": "11 Imp Horns · Catgirl (1:1)",
        "aspect": "1:1",
        "official_res": "528×528 / 720×720",
        "image_rel": "inputs/catgirl_01_devil_frame0.png",
        "audio_rel": "inputs/catgirl_01_devil.wav",
        "official_rel": "official/catgirl_01_devil_r4090.mp4",
        "official_720_rel": "official/catgirl_01_devil_r5090.mp4",
        "source_url": "https://joi.qq.com/#tiers",
        "prompt": "She flashes a mischievous little grin as tiny red devil horns sprout on her head and a pair of small bat wings spreads behind her, finishing with a wink.",
    },
    {
        "id": "puppy_05_hearts_wink",
        "source_kind": "tiers",
        "group": "tiers_stylized",
        "group_zh": "多档 1:1 · 3D 萌宠特效",
        "group_en": "Multi-Tier 1:1 · 3D Puppy VFX",
        "title_zh": "12 卡通小狗 · 眨眼挥爪爱心 (1:1)",
        "title_en": "12 Wink & Paw Wave · Puppy (1:1)",
        "aspect": "1:1",
        "official_res": "528×528 / 720×720",
        "image_rel": "inputs/puppy_05_hearts_wink_frame0.png",
        "audio_rel": "inputs/puppy_05_hearts_wink.wav",
        "official_rel": "official/puppy_05_hearts_wink_r4090.mp4",
        "official_720_rel": "official/puppy_05_hearts_wink_r5090.mp4",
        "source_url": "https://joi.qq.com/#tiers",
        "prompt": "The cute puppy grins happily, winks one eye, and raises a front paw to wave at the camera while small pink hearts and sparkles float around it.",
    },
]


def _default_joi_python() -> Path | None:
    env_py = os.environ.get("JOI_PYTHON", "").strip()
    if env_py:
        p = Path(env_py)
        return p if p.is_file() else None
    for cand in (
        Path("/root/venvs/joi_turbo/bin/python"),
        DEFAULT_JOI_BASE / "repo" / ".venv" / "bin" / "python",
    ):
        if cand.is_file():
            return cand
    return None


def _default_joi_repo() -> Path | None:
    env_dir = os.environ.get("JOI_REPO_DIR", "").strip()
    if env_dir:
        p = Path(env_dir)
        return p if (p / "run.py").is_file() else None
    cand = DEFAULT_JOI_BASE / "repo"
    return cand if (cand / "run.py").is_file() else None


def _default_joi_model_root() -> Path:
    env_dir = os.environ.get("JOI_MODEL_ROOT", "").strip()
    if env_dir:
        return Path(env_dir)
    return DEFAULT_JOI_BASE / "models"


def _default_joi_demos_dir() -> Path:
    env_dir = os.environ.get("JOI_DEMOS_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return DEFAULT_JOI_BASE / "official_demos"


def _default_joi_bench_dir() -> Path:
    env_dir = os.environ.get("JOI_BENCH_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return DEFAULT_JOI_BASE / "official_compare"


def _probe_gpu_info() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,memory.used,memory.free,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0]
        name, cap, used, free, total, util = [x.strip() for x in out.split(",")]
        return {
            "name": name,
            "compute_cap": cap,
            "used_mib": int(used),
            "free_mib": int(free),
            "total_mib": int(total),
            "util_pct": int(util),
        }
    except Exception:
        return {}


class JoiAvatarService:
    """Backend controller for Joi C1-Avatar Turbo inside LocAvatar Web Demo."""

    def __init__(self) -> None:
        self.joi_python = _default_joi_python()
        self.joi_repo = _default_joi_repo()
        self.model_root = _default_joi_model_root()
        self.demos_dir = _default_joi_demos_dir()
        self.bench_dir = _default_joi_bench_dir()
        self.wrapper_script = REPO_ROOT / "engines" / "nvidia" / "joi" / "run_joi_turbo.py"
        self.out_dir = REPO_ROOT / "runs" / "joi_live"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir = self.out_dir / "uploads"
        self.upload_dir.mkdir(parents=True, exist_ok=True)

        self._lock = asyncio.Lock()
        self.busy = False
        self.last_metrics: dict[str, Any] | None = None
        self._preset_map = {p["id"]: p for p in OFFICIAL_PRESETS}

    def _check_weights_ready(self) -> dict[str, Any]:
        root = self.model_root
        core_ok = (
            (root / "weights" / "turbo" / "avatar.pt").is_file()
            and (root / "weights" / "taeh3.safetensors").is_file()
        )
        quicksr_ok = (root / "weights" / "quicksrnet_small_1.5x.safetensors").is_file()
        vae_ok = (
            (root / "models" / "MiniMax-H3" / "audio_vae" / "diffusion_pytorch_model.safetensors").is_file()
            and (root / "models" / "MiniMax-H3" / "vae" / "diffusion_pytorch_model-00001-of-00003.safetensors").is_file()
            and (root / "models" / "MiniMax-H3" / "vae" / "diffusion_pytorch_model-00002-of-00003.safetensors").is_file()
            and (root / "models" / "MiniMax-H3" / "vae" / "diffusion_pytorch_model-00003-of-00003.safetensors").is_file()
        )
        qwen_vision_ok = (root / "models" / "qwen_text_encoder" / "model.visual.safetensors").is_file()
        layers_dir = root / "models" / "qwen_text_encoder" / "llm_layers"
        layer_count = len(list(layers_dir.glob("layer_*.safetensors"))) if layers_dir.is_dir() else 0
        embed_ok = (layers_dir / "embed_tokens.safetensors").is_file()
        layers_ok = embed_ok and layer_count == 50
        recavsr_ok = (root / "weights" / "recavsr_720p" / "transformer.safetensors").is_file()
        recavsr_native_bin = REPO_ROOT / "build-joi-sm89" / "bin" / "recavsr720_native"
        recavsr_native_ok = (
            recavsr_native_bin.is_file()
            and (root / "weights" / "recavsr_720p" / "recavsr720_fp8.safetensors").is_file()
            and (root / "weights" / "recavsr_720p" / "flashdecoder.safetensors").is_file()
        )
        return {
            "core_ok": core_ok,
            "quicksr_ok": quicksr_ok,
            "vae_ok": vae_ok,
            "qwen_vision_ok": qwen_vision_ok,
            "layers_ok": layers_ok,
            "layer_count": layer_count,
            "recavsr_ok": recavsr_ok,
            "recavsr_native_ok": recavsr_native_ok,
            "upload_ready": bool(core_ok and quicksr_ok and vae_ok and qwen_vision_ok and layers_ok),
        }

    def available(self) -> bool:
        w = self._check_weights_ready()
        return bool(
            self.joi_python
            and self.joi_python.is_file()
            and self.joi_repo
            and self.joi_repo.is_dir()
            and self.wrapper_script.is_file()
            and w["upload_ready"]
        )

    def _preset_base(self, p: dict[str, Any]) -> Path:
        return (self.bench_dir / "tiers") if p.get("source_kind") == "tiers" else self.demos_dir

    def _list_presets(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for p in OFFICIAL_PRESETS:
            base = self._preset_base(p)
            is_tier = p.get("source_kind") == "tiers"
            img = base / p["image_rel"]
            aud = base / p["audio_rel"]
            off = base / p["official_rel"]
            if not img.is_file():
                continue
            cached_outputs: dict[str, str] = {}
            cached_metrics: dict[str, Any] = {}
            if is_tier:
                t_out = self.bench_dir / "tiers" / "outputs"
                for prof, fname in (("sr528", f"{p['id']}_sr528"), ("recavsr720", f"{p['id']}_hq720")):
                    out_mp4 = t_out / f"{fname}.mp4"
                    out_json = t_out / f"{fname}.json"
                    if out_mp4.is_file():
                        cached_outputs[prof] = f"/api/joi/report/tiers/outputs/{out_mp4.name}"
                    if out_json.is_file():
                        try:
                            cached_metrics[prof] = json.loads(out_json.read_text(encoding="utf-8"))
                        except Exception:
                            pass
            else:
                for prof in ("full36_nanovsr", "recavsr720", "sr528", "h3only352"):
                    out_mp4 = self.bench_dir / "outputs" / f"{p['id']}_{prof}.mp4"
                    out_json = self.bench_dir / "outputs" / f"{p['id']}_{prof}.json"
                    if out_mp4.is_file():
                        cached_outputs[prof] = f"/api/joi/report/outputs/{out_mp4.name}"
                    if out_json.is_file():
                        try:
                            cached_metrics[prof] = json.loads(out_json.read_text(encoding="utf-8"))
                        except Exception:
                            pass
            items.append(
                {
                    "id": p["id"],
                    "group": p["group"],
                    "group_zh": p["group_zh"],
                    "group_en": p["group_en"],
                    "title_zh": p["title_zh"],
                    "title_en": p["title_en"],
                    "aspect": p["aspect"],
                    "official_res": p["official_res"],
                    "image_url": f"/api/joi/preset/{p['id']}/image",
                    "audio_url": f"/api/joi/preset/{p['id']}/audio" if aud.is_file() else "",
                    "official_url": f"/api/joi/preset/{p['id']}/official" if off.is_file() else "",
                    "source_url": p["source_url"],
                    "prompt": p["prompt"],
                    "cached_outputs": cached_outputs,
                    "cached_metrics": cached_metrics,
                }
            )
        return items

    def register_routes(self, app: web.Application) -> None:
        app.router.add_get("/api/joi/status", self.handle_status)
        app.router.add_get("/api/joi/preset/{preset_id}/{kind}", self.handle_preset_asset)
        app.router.add_post("/api/joi/generate", self.handle_generate)
        app.router.add_get("/api/joi/output/{filename}", self.handle_output)
        app.router.add_get("/api/joi/report", self.handle_report_index)
        app.router.add_get("/api/joi/report/", self.handle_report_index)
        app.router.add_get("/api/joi/report/{subpath:.+}", self.handle_report_static)

    async def handle_status(self, _request: web.Request) -> web.Response:
        weights = self._check_weights_ready()
        gpu = _probe_gpu_info()
        report_html = self.bench_dir / "index.html"
        tiers_html = self.bench_dir / "tiers" / "index.html"
        profiles = [
            {
                "id": "sr528",
                "label_zh": "540p 实时默认 (RTX 4090 实测 26.9~43.8 fps · 11.6~13.6 GiB)",
                "label_en": "540p Realtime Default (RTX 4090 26.9–43.8 fps · 11.6–13.6 GiB)",
                "ready": bool(weights["upload_ready"]),
            },
            {
                "id": "recavsr720",
                "label_zh": "720p 画质优先 (纯 C++20/CUDA Full-44L + 36L VAE + ReCaVSR-5B FP8)",
                "label_en": "720p Quality-First (Pure C++20/CUDA Full-44L + 36L VAE + ReCaVSR-5B FP8)",
                "ready": bool(weights["upload_ready"] and (weights["recavsr_native_ok"] or weights["recavsr_ok"])),
            },
            {
                "id": "full36_nanovsr",
                "label_zh": "704p 无网格保真 (纯 C++20/CUDA Full-36L VAE + 重叠窗 NanoVSR 2×)",
                "label_en": "704p Grid-Free Fidelity (Pure C++20/CUDA Full-36L VAE + Overlapped NanoVSR 2×)",
                "ready": bool((REPO_ROOT / "build-joi-sm89" / "bin" / "joi_native").is_file()),
            },
            {
                "id": "h3only352",
                "label_zh": "352p 原生极速 (无超分 · 最低延迟与显存)",
                "label_en": "352p Native Ultra-Fast (No SR · Lowest Latency/VRAM)",
                "ready": bool(weights["core_ok"] and weights["vae_ok"] and weights["qwen_vision_ok"] and weights["layers_ok"]),
            },
        ]
        return web.json_response(
            {
                "available": self.available(),
                "busy": self.busy,
                "engine_name": "Joi C1-Avatar Turbo · 44L H3 W4A8 + Pure C++ ReCaVSR-5B FP8",
                "hf_pack_url": "https://huggingface.co/locraftapp/joi-c1-avatar-turbo",
                "upstream_url": "https://huggingface.co/tencent/Joi-C1-Avatar",
                "github_url": "https://github.com/Tencent/Joi-C1-Avatar",
                "demo_site_url": "https://joi.qq.com/",
                "compare_report_url": "/api/joi/report/" if report_html.is_file() else "",
                "tiers_report_url": "/api/joi/report/tiers/index.html" if tiers_html.is_file() else "",
                "model_root": str(self.model_root),
                "weights": weights,
                "gpu": gpu,
                "profiles": profiles,
                "quick_prompts": QUICK_PROMPTS,
                "presets": self._list_presets(),
                "last_metrics": self.last_metrics,
            }
        )

    async def handle_preset_asset(self, request: web.Request) -> web.StreamResponse:
        preset_id = request.match_info["preset_id"]
        kind = request.match_info["kind"]
        preset = self._preset_map.get(preset_id)
        if not preset:
            raise web.HTTPNotFound(text="Unknown Joi preset")
        rel_map = {
            "image": preset["image_rel"],
            "audio": preset["audio_rel"],
            "official": preset["official_rel"],
        }
        rel = rel_map.get(kind)
        if not rel:
            raise web.HTTPBadRequest(text="Invalid asset kind")
        path = self._preset_base(preset) / rel
        if not path.is_file():
            raise web.HTTPNotFound(text=f"Missing preset file: {path.name}")
        return web.FileResponse(path)

    async def handle_output(self, request: web.Request) -> web.StreamResponse:
        filename = Path(request.match_info["filename"]).name
        path = self.out_dir / filename
        if not path.is_file():
            raise web.HTTPNotFound(text="Output not found")
        return web.FileResponse(path)

    async def handle_report_index(self, _request: web.Request) -> web.StreamResponse:
        path = self.bench_dir / "index.html"
        if not path.is_file():
            raise web.HTTPNotFound(text="Comparison report not generated yet")
        return web.FileResponse(path)

    async def handle_report_static(self, request: web.Request) -> web.StreamResponse:
        subpath = request.match_info["subpath"]
        base = self.bench_dir.resolve()
        target = (base / subpath).resolve()
        if not str(target).startswith(str(base)):
            raise web.HTTPForbidden(text="Forbidden path")
        if target.is_file():
            return web.FileResponse(target)
        # Fallback: serve official demo assets when report references demos/*
        if subpath.startswith("demos/"):
            rel = subpath.removeprefix("demos/")
            alt = (self.demos_dir.resolve() / rel).resolve()
            if str(alt).startswith(str(self.demos_dir.resolve())) and alt.is_file():
                return web.FileResponse(alt)
        raise web.HTTPNotFound(text="Report asset not found")

    async def handle_generate(self, request: web.Request) -> web.Response:
        if not self.available():
            return web.json_response(
                {"error": "Joi C1-Avatar Turbo runtime or weights are not ready yet."},
                status=503,
            )

        gpu = _probe_gpu_info()
        if gpu and gpu.get("free_mib", 0) < 17500:
            return web.json_response(
                {
                    "error": (
                        f"GPU 显存不足（当前空闲 {gpu.get('free_mib')} MiB / 总计 {gpu.get('total_mib')} MiB，"
                        "Joi C1-Avatar Turbo 需约 18–19 GiB 空闲显存），请等待当前 GPU 任务完成后再试。"
                    )
                },
                status=503,
            )

        if self._lock.locked():
            return web.json_response({"error": "Another Joi generation is already running."}, status=409)

        reader = await request.multipart()
        fields: dict[str, str] = {}
        uploaded_image: Path | None = None
        uploaded_audio: Path | None = None
        job_id = uuid.uuid4().hex[:10]

        while True:
            part = await reader.next()
            if part is None:
                break
            name = part.name or ""
            if part.filename:
                ext = Path(part.filename).suffix.lower() or (".png" if name == "image" else ".wav")
                dst = self.upload_dir / f"{job_id}_{name}{ext}"
                with dst.open("wb") as f:
                    while True:
                        chunk = await part.read_chunk(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                if name == "image":
                    uploaded_image = dst
                elif name == "audio":
                    uploaded_audio = dst
            else:
                fields[name] = (await part.text()).strip()

        preset_id = fields.get("preset_id", "")
        preset = self._preset_map.get(preset_id)
        profile = fields.get("profile", "sr528")
        if profile not in ("sr528", "h3only352", "recavsr720", "full36_nanovsr"):
            profile = "recavsr720"
        prompt = fields.get("prompt", "")
        use_audio = fields.get("use_audio", "true").lower() not in ("0", "false", "no", "off")

        p_base = self._preset_base(preset) if preset else self.demos_dir
        img_path = uploaded_image or (p_base / preset["image_rel"] if preset else None)
        aud_path: Path | None = None
        if use_audio:
            aud_path = uploaded_audio or (p_base / preset["audio_rel"] if preset else None)
        if not img_path or not img_path.is_file():
            return web.json_response({"error": "Missing portrait image."}, status=400)
        if not prompt and preset:
            prompt = preset["prompt"]

        out_mp4 = self.out_dir / f"joi_{job_id}_{profile}.mp4"
        out_json = self.out_dir / f"joi_{job_id}_{profile}.json"
        work_dir = self.out_dir / f"work_{job_id}"

        cmd = [
            sys.executable,
            str(self.wrapper_script),
            "--profile",
            profile,
            "--image",
            str(img_path),
            "--out-video",
            str(out_mp4),
            "--out-metrics",
            str(out_json),
            "--work-dir",
            str(work_dir),
        ]
        if aud_path and aud_path.is_file():
            cmd.extend(["--audio", str(aud_path)])
        if prompt:
            cmd.extend(["--prompt", prompt])

        async with self._lock:
            self.busy = True
            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                )
                stdout_b, _ = await proc.communicate()
                log_text = stdout_b.decode("utf-8", errors="replace")
                if proc.returncode != 0 or not out_mp4.is_file():
                    LOG.error("Joi generation failed (rc=%s):\n%s", proc.returncode, log_text[-2000:])
                    return web.json_response(
                        {"error": f"Joi generation failed (rc={proc.returncode}): {log_text[-600:]}"},
                        status=500,
                    )
                metrics = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}
                self.last_metrics = metrics
                return web.json_response(
                    {
                        "video_url": f"/api/joi/output/{out_mp4.name}",
                        "metrics": metrics,
                    }
                )
            finally:
                self.busy = False


def run_standalone() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Standalone zero-GPU LocAvatar Web Demo (Joi C1-Avatar Turbo mode)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8894)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    dist = REPO_ROOT / "apps" / "web" / "dist"
    app = web.Application(client_max_size=128 * 1024 * 1024)
    joi_service = JoiAvatarService()
    joi_service.register_routes(app)

    async def index(_request: web.Request) -> web.StreamResponse:
        html_path = dist / "index.html"
        if not html_path.is_file():
            return web.Response(text="Frontend not built yet. Run npm run build in apps/web.", status=503)
        return web.FileResponse(html_path)

    async def dummy_status(_request: web.Request) -> web.Response:
        return web.json_response({"phase": "ready", "error": None, "languages": ["zh", "en"], "busy": False})

    app.router.add_get("/", index)
    app.router.add_get("/avatar-live.html", index)
    app.router.add_get("/api/avatar-live/status", dummy_status)
    if (dist / "assets").is_dir():
        app.router.add_static("/assets", dist / "assets")

    LOG.info("Starting standalone LocAvatar Joi C1-Avatar Turbo Web Demo on http://%s:%d/?mode=joi", args.host, args.port)
    web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    run_standalone()
