#!/usr/bin/env python3
"""SenseNova-Realita-V1.0 (H3) ComfyUI-layout model bundle resolver."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

def _default_h3_model_root() -> Path:
    env = os.environ.get("LOCAVATAR_H3_MODELS")
    if env:
        return Path(env)
    repo_root = Path(__file__).resolve().parents[4]
    for candidate in (
        repo_root / "models" / "h3-realtime",
        repo_root / "models" / "SenseNova-Realita-V1.0-Comfyui",
        repo_root.parent / "models" / "h3-realtime",
        repo_root.parent / "models" / "SenseNova-Realita-V1.0-Comfyui",
    ):
        if candidate.is_dir():
            return candidate
    return repo_root / "models" / "h3-realtime"


DEFAULT_H3_MODEL_ROOT = _default_h3_model_root()

DIT_VARIANTS = {
    "nvfp4-svdquant": "minimax_h3_sensenova_realita_v1_pruned_svdquant_nvfp4.safetensors",
    "nvfp4-dwd": "minimax_h3_sensenova_realita_v1_pi15_dwd_nvfp4_convrot.safetensors",
    "nvfp4-base": "minimax_h3_sensenova_realita_v1_pruned_nvfp4_convrot.safetensors",
    "int8": "minimax_h3_sensenova_realita_v1_pruned_int8_convrot.safetensors",
}

LORA_PRESETS = {
    "pi-2step-dwd": "pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors",
    "pi-4step-dwd": "pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors",
    "pi-2step": "pi_h3_1_5_2step_adapter/diffusion_pytorch_model.safetensors",
    "pika-2step": "pika_h3_flex_turbo_2step_draft_ref2va.safetensors",
}


@dataclass(frozen=True)
class H3BundlePaths:
    root: Path
    dit: Path
    text_encoder: Path
    tokenizer: Path
    video_vae: Path
    condition_vae: Path
    audio_vae: Path
    lora: Path | None
    latent_upscaler: Path | None
    nanovsr: Path | None

    def to_engine_models_dict(self, include_audio_vae: bool = True) -> dict[str, str]:
        paths = {
            "dit": str(self.dit.resolve()),
            "text_encoder": str(self.text_encoder.resolve()),
            "video_vae": str(self.video_vae.resolve()),
            "condition_vae": str(self.condition_vae.resolve()),
        }
        if include_audio_vae and self.audio_vae.is_file():
            paths["audio_vae"] = str(self.audio_vae.resolve())
        return paths


_CACHED_SM_MAJOR: int | None = None


def _detect_sm_major() -> int:
    """Return local CUDA GPU compute capability major (e.g. 12 for RTX 5090, 8 for RTX 4090)."""
    global _CACHED_SM_MAJOR
    if _CACHED_SM_MAJOR is not None:
        return _CACHED_SM_MAJOR
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            _CACHED_SM_MAJOR = int(out.splitlines()[0].strip().split(".")[0])
            return _CACHED_SM_MAJOR
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            _CACHED_SM_MAJOR = int(torch.cuda.get_device_capability(0)[0])
            return _CACHED_SM_MAJOR
    except Exception:
        pass
    _CACHED_SM_MAJOR = 0
    return _CACHED_SM_MAJOR


def resolve_dit(root: Path, variant: str = "nvfp4-base", explicit_dit: Path | None = None) -> Path:
    if explicit_dit is not None:
        return explicit_dit.resolve()
    if variant == "nvfp4-auto":
        # Blackwell SM120+ prefers SVDQuant-r32 NVFP4 (hardware W4A4 FP4 TC).
        # RTX 4090 (SM89) prefers ConvRot-256 NVFP4 (W4A8 INT8 TC, no rank-32 overhead),
        # and falls back seamlessly to SVDQuant-r32 W4A8 INT8 TC if only the SVDQuant checkpoint is present.
        candidates = (
            ("nvfp4-svdquant", "nvfp4-base", "int8")
            if _detect_sm_major() >= 12
            else ("nvfp4-base", "nvfp4-svdquant", "int8")
        )
        for cand_key in candidates:
            cand = root / "diffusion_models" / DIT_VARIANTS[cand_key]
            if cand.is_file():
                return cand.resolve()
    rel = DIT_VARIANTS.get(variant, variant)
    candidate = root / "diffusion_models" / rel
    if candidate.is_file():
        return candidate.resolve()
    direct = Path(variant)
    if direct.is_file():
        return direct.resolve()
    raise FileNotFoundError(
        f"H3 DiT checkpoint not found for variant '{variant}' under {root / 'diffusion_models'}"
    )


def resolve_lora(root: Path, lora: str | Path | None) -> Path | None:
    if not lora or str(lora).lower() == "none":
        return None
    name = str(lora)
    rel = LORA_PRESETS.get(name, name)
    candidate = root / "loras" / rel
    if candidate.is_file():
        return candidate.resolve()
    direct = Path(name)
    if direct.is_file():
        return direct.resolve()
    raise FileNotFoundError(f"H3 LoRA not found for '{lora}' under {root / 'loras'}")


def resolve_bundle(
    root: Path | None = None,
    *,
    variant: str = "nvfp4-base",
    explicit_dit: Path | None = None,
    lora: str | Path | None = None,
    vae: str = "fast8",
) -> H3BundlePaths:
    model_root = (root or DEFAULT_H3_MODEL_ROOT).resolve()
    dit = resolve_dit(model_root, variant=variant, explicit_dit=explicit_dit)
    te_nvfp4 = model_root / "text_encoders" / "qwen3vl_32b_minimax_h3_nvfp4_convrot.safetensors"
    te_int8 = model_root / "text_encoders" / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
    text_encoder = (te_nvfp4 if te_nvfp4.is_file() else te_int8).resolve()
    tokenizer = (model_root / "tokenizer" / "tokenizer.json").resolve()
    full_vae = (model_root / "vae" / "minimax_h3_video_vae_fp16.safetensors").resolve()
    fast8_vae = (model_root / "vae" / "fast-8L" / "decoder.safetensors").resolve()
    sol24_bf16 = (model_root / "vae" / "fast_h3_vae_noncausal_24l_bf16.safetensors").resolve()
    sol24_f32 = (model_root / "vae" / "sol_h3_vae.safetensors").resolve()
    sol24_vae = sol24_bf16 if sol24_bf16.is_file() else sol24_f32
    if vae == "sol24" and sol24_vae.is_file():
        video_vae = sol24_vae
    elif vae == "fast8" and fast8_vae.is_file():
        video_vae = fast8_vae
    elif vae == "auto":
        video_vae = sol24_vae if sol24_vae.is_file() else (fast8_vae if fast8_vae.is_file() else full_vae)
    else:
        video_vae = full_vae
    audio_vae = (model_root / "vae" / "minimax_h3_audio_vae_fp32.safetensors").resolve()
    lora_path = resolve_lora(model_root, lora)
    latent_upscaler = model_root / "upscale_models" / "minimax_h3_latent_upscaler_3d_v1_fp16.safetensors"
    nanovsr = model_root / "upscale_models" / "nanovsr_644k_x4.safetensors"

    for label, path in (
        ("dit", dit),
        ("text_encoder", text_encoder),
        ("tokenizer", tokenizer),
        ("condition_vae", full_vae),
        ("video_vae", video_vae),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required H3 bundle component '{label}': {path}")

    return H3BundlePaths(
        root=model_root,
        dit=dit,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        video_vae=video_vae,
        condition_vae=full_vae,
        audio_vae=audio_vae,
        lora=lora_path,
        latent_upscaler=latent_upscaler.resolve() if latent_upscaler.is_file() else None,
        nanovsr=nanovsr.resolve() if nanovsr.is_file() else None,
    )


def inspect_bundle(root: Path) -> dict:
    root = root.resolve()
    info = {"root": str(root), "exists": root.is_dir(), "components": {}}
    if not root.is_dir():
        return info
    for sub in ("diffusion_models", "text_encoders", "tokenizer", "vae", "loras", "upscale_models"):
        subdir = root / sub
        entries = []
        if subdir.is_dir():
            for fp in sorted(subdir.rglob("*")):
                if fp.is_file():
                    entries.append({
                        "path": str(fp.relative_to(root)),
                        "bytes": fp.stat().st_size,
                    })
        info["components"][sub] = entries
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect SenseNova-Realita-V1.0 (H3) model bundle.")
    parser.add_argument("--models", type=Path, default=DEFAULT_H3_MODEL_ROOT)
    parser.add_argument("--variant", default="nvfp4-base")
    parser.add_argument("--lora", default=None)
    parser.add_argument("--vae", choices=("fast8", "sol24", "full", "auto"), default="fast8")
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()

    if args.inspect:
        print(json.dumps(inspect_bundle(args.models), indent=2))
        return
    bundle = resolve_bundle(args.models, variant=args.variant, lora=args.lora, vae=args.vae)
    print(json.dumps({
        "root": str(bundle.root),
        "models": bundle.to_engine_models_dict(),
        "tokenizer": str(bundle.tokenizer),
        "lora": str(bundle.lora) if bundle.lora else None,
        "latent_upscaler": str(bundle.latent_upscaler) if bundle.latent_upscaler else None,
        "nanovsr": str(bundle.nanovsr) if bundle.nanovsr else None,
    }, indent=2))


if __name__ == "__main__":
    main()
