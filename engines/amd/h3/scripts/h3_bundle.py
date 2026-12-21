#!/usr/bin/env python3
"""SenseNova-Realita-V1.0 (H3) ComfyUI-layout model bundle resolver."""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_H3_MODEL_ROOT = Path(
    os.environ.get(
        "LOCAVATAR_H3_MODELS",
        str(Path(__file__).resolve().parents[4] / "models" / "SenseNova-Realita-V1.0-Comfyui"),
    )
)

DIT_VARIANTS = {
    "nvfp4-auto": "minimax_h3_sensenova_realita_v1_pruned_nvfp4_convrot.safetensors",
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


def resolve_dit(root: Path, variant: str = "nvfp4-base", explicit_dit: Path | None = None) -> Path:
    if explicit_dit is not None:
        return explicit_dit.resolve()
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
    text_encoder_int8 = (model_root / "text_encoders" / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors").resolve()
    text_encoder_nvfp4 = (model_root / "text_encoders" / "qwen3vl_32b_minimax_h3_nvfp4_convrot.safetensors").resolve()
    text_encoder = text_encoder_int8 if text_encoder_int8.is_file() else text_encoder_nvfp4
    tokenizer = (model_root / "tokenizer" / "tokenizer.json").resolve()
    full_vae = (model_root / "vae" / "minimax_h3_video_vae_fp16.safetensors").resolve()
    fast8_vae = (model_root / "vae" / "fast-8L" / "decoder.safetensors").resolve()
    video_vae = fast8_vae if (vae in ("fast8", "auto") and fast8_vae.is_file()) else full_vae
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
    parser.add_argument("--vae", choices=("fast8", "full"), default="fast8")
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
