#!/usr/bin/env python3
"""Model bundle resolver for SoulX-FlashHead-1.3B Lite inside LocAvatar."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ENGINE_DIR = SCRIPT_DIR.parent
REPO_ROOT = SCRIPT_DIR.parents[3]


@dataclass(frozen=True)
class FlashHeadBundle:
    model_root: Path
    wav2vec_dir: Path
    nanovsr: Path | None


def default_flashhead_model_root() -> Path:
    env = os.environ.get("LOCAVATAR_FLASHHEAD_MODELS")
    if env:
        return Path(env)
    for base in (REPO_ROOT / "models", REPO_ROOT.parent / "models"):
        for name in ("SoulX-FlashHead-1_3B-Lite", "SoulX-FlashHead-1_3B", "flashhead-lite"):
            cand = base / name
            if (cand / "Model_Lite").is_dir() and (cand / "VAE_LTX").is_dir():
                return cand
    return REPO_ROOT / "models" / "SoulX-FlashHead-1_3B-Lite"


def default_wav2vec_dir(flashhead_root: Path | None = None, s3_models: Path | None = None) -> Path:
    env = os.environ.get("LOCAVATAR_WAV2VEC_DIR")
    if env:
        return Path(env)
    candidates: list[Path] = []
    if flashhead_root is not None:
        candidates.append(flashhead_root / "wav2vec2-base-960h")
    if s3_models is not None:
        candidates.append(s3_models / "audio_encoders" / "vidu_s3_wav2vec2_base_960h")
    for base in (REPO_ROOT / "models", REPO_ROOT.parent / "models"):
        candidates.extend([
            base / "wav2vec2-base-960h",
            base / "avatar-mini-int4" / "audio_encoders" / "vidu_s3_wav2vec2_base_960h",
        ])
    for cand in candidates:
        if (cand / "config.json").is_file():
            return cand
    return REPO_ROOT / "models" / "wav2vec2-base-960h"


def default_nanovsr_path(flashhead_root: Path | None = None, s3_models: Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if flashhead_root is not None:
        candidates.append(flashhead_root / "upscale_models" / "nanovsr_644k_x4.safetensors")
    if s3_models is not None:
        candidates.append(s3_models / "upscale_models" / "nanovsr_644k_x4.safetensors")
    for base in (REPO_ROOT / "models", REPO_ROOT.parent / "models"):
        candidates.extend([
            base / "avatar-mini-int4" / "upscale_models" / "nanovsr_644k_x4.safetensors",
            base / "h3-realtime" / "upscale_models" / "nanovsr_644k_x4.safetensors",
            base / "SenseNova-Realita-V1.0-Comfyui" / "upscale_models" / "nanovsr_644k_x4.safetensors",
        ])
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def resolve_bundle(
    model_root: Path | None = None,
    wav2vec_dir: Path | None = None,
    s3_models: Path | None = None,
) -> FlashHeadBundle:
    root = (model_root or default_flashhead_model_root()).resolve()
    if not (root / "Model_Lite").is_dir() or not (root / "VAE_LTX").is_dir():
        raise FileNotFoundError(
            f"Incomplete SoulX-FlashHead Lite model root: {root} "
            "(expected Model_Lite/ and VAE_LTX/ subdirectories)"
        )
    w2v = (wav2vec_dir or default_wav2vec_dir(root, s3_models)).resolve()
    if not (w2v / "config.json").is_file():
        raise FileNotFoundError(
            f"Cannot locate wav2vec2-base-960h at {w2v}. "
            "Pass --wav2vec-dir or set LOCAVATAR_WAV2VEC_DIR."
        )
    nanovsr = default_nanovsr_path(root, s3_models)
    return FlashHeadBundle(model_root=root, wav2vec_dir=w2v, nanovsr=nanovsr)
