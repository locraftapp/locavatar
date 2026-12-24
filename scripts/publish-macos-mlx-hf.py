#!/usr/bin/env python3
"""Create and upload the 4 macOS MLX Hugging Face repos under `locraftapp`,
then generate SHA-256 pinned macOS MLX manifests in `apps/desktop/src-tauri/resources/`.

Repositories created/updated:
  1. locraftapp/vidu-s3-avatar-mini-mlx
  2. locraftapp/h3-realtime-mlx
  3. locraftapp/wearact-480p-mlx
  4. locraftapp/loxi-edit-mlx

Requires `HF_TOKEN` or prior `hf auth login` with write permission to `locraftapp`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

REPO_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = REPO_ROOT / "apps/desktop/src-tauri/resources"

DEFAULT_S3_DIR = Path("/Volumes/BANQ/Workspace/locraft/model-release-20261120/Vidu-S3")
DEFAULT_H3_DIR = Path("/Volumes/BANQ/Workspace/locraft/models/H3-Realita")
DEFAULT_WA_DIR = Path("/Volumes/BANQ/Workspace/locraft/models/WearAct-480p")
DEFAULT_LX_DIR = Path("/Volumes/BANQ/Workspace/locraft/models/Loxi-Edit")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(8 * 1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def collect_files(base: Path, rel_paths: list[str]) -> list[tuple[Path, str]]:
    """Expand files/dirs (following symlinks) into `(abs_src, rel_in_repo)` pairs."""
    out: list[tuple[Path, str]] = []
    for rel in rel_paths:
        p = base / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing required path: {p}")
        if p.is_file():
            out.append((p.resolve(), rel))
        else:
            for child in sorted(p.rglob("*")):
                if child.is_file():
                    rel_parts = child.relative_to(base).parts
                    if any(part.startswith(".") for part in rel_parts):
                        continue
                    child_rel = child.relative_to(base).as_posix()
                    out.append((child.resolve(), child_rel))
    return out


def stage_tree(files: list[tuple[Path, str]], stage_root: Path, readme_text: str) -> None:
    for src, rel in files:
        dst = stage_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(src, dst)
    readme_dst = stage_root / "README.md"
    if readme_dst.is_symlink() or readme_dst.exists():
        readme_dst.unlink()
    readme_dst.write_text(readme_text, encoding="utf-8")


def write_manifest(
    out_path: Path,
    *,
    repo: str,
    revision: str,
    variant: str,
    components: list[dict],
    dry_run: bool = False,
) -> None:
    total = sum(c["size_bytes"] for c in components)
    payload = {
        "schema": 1,
        "repo": repo,
        "revision": revision,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "variant": variant,
        "total_bytes": total,
        "components": components,
    }
    if dry_run:
        print(f"[DRY RUN] Would write manifest: {out_path} ({len(components)} components, {total / 1e9:.2f} GB, rev={revision[:10]})")
        return
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote manifest: {out_path} ({len(components)} components, {total / 1e9:.2f} GB, rev={revision[:10]})")


def build_component(comp_id: str, label: str, required: bool, base: Path, rel_paths: list[str], *, skip_hash: bool = False) -> dict:
    entries = []
    for src, rel in collect_files(base, rel_paths):
        sz = src.stat().st_size
        if skip_hash:
            digest = "0" * 64
        else:
            print(f"  [sha256] {rel} ({sz / 1e6:.1f} MB)...", flush=True)
            digest = sha256_file(src)
        entries.append({"path": rel, "size": sz, "sha256": digest})
    return {
        "id": comp_id,
        "label": label,
        "required": required,
        "size_bytes": sum(e["size"] for e in entries),
        "files": entries,
    }


def upload_repo(
    api: HfApi,
    repo_id: str,
    files: list[tuple[Path, str]],
    readme_text: str,
    sha_map: dict[str, str],
    dry_run: bool,
) -> str:
    if dry_run:
        print(f"[DRY RUN] Would create & upload {repo_id} ({len(files)} files)")
        return "main"
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)

    # Check already-uploaded files for idempotent resume
    existing: dict[str, tuple[int, str | None]] = {}
    try:
        for item in api.list_repo_tree(repo_id=repo_id, recursive=True, repo_type="model"):
            if getattr(item, "type", None) == "file" or hasattr(item, "size"):
                lfs = getattr(item, "lfs", None)
                lfs_sha = getattr(lfs, "sha256", None) if lfs is not None else None
                existing[item.path] = (getattr(item, "size", -1), lfs_sha)
    except Exception:
        pass

    small_ops: list[CommitOperationAdd] = []
    large_files: list[tuple[Path, str]] = []
    for src, rel in files:
        sz = src.stat().st_size
        want_sha = sha_map.get(rel)
        prev = existing.get(rel)
        if prev is not None and prev[0] == sz and (prev[1] is None or want_sha is None or prev[1] == want_sha):
            print(f"  [skip existing] {rel} ({sz / 1e6:.1f} MB)", flush=True)
            continue
        if sz >= 500 * 1024 * 1024:
            large_files.append((src, rel))
        else:
            small_ops.append(CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(src)))

    # Always ensure README.md is up to date
    small_ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme_text.encode("utf-8")))

    if small_ops:
        print(f"  [upload batch] {len(small_ops)} small/medium files -> {repo_id}...", flush=True)
        api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=small_ops,
            commit_message="Upload Apple Silicon Swift MLX metadata & small weights",
        )

    for idx, (src, rel) in enumerate(large_files, 1):
        sz_gb = src.stat().st_size / 1e9
        print(f"  [upload {idx}/{len(large_files)}] {rel} ({sz_gb:.2f} GB) -> {repo_id}...", flush=True)
        api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=[CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(src))],
            commit_message=f"Upload {rel}",
        )

    info = api.repo_info(repo_id=repo_id, repo_type="model")
    rev = info.sha or "main"
    print(f"Uploaded {repo_id} -> revision {rev}", flush=True)
    return rev


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--org", default="locraftapp")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", nargs="*", choices=["s3", "h3", "wearact", "loxi"], default=["loxi", "wearact", "s3", "h3"])
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HG_TOKEN") or None
    api = HfApi(token=token)
    if not args.dry_run:
        me = api.whoami()
        print(f"Authenticated on HF as: {me.get('name')}", flush=True)

    # 1. Vidu-S3 Avatar Mini MLX
    if "s3" in args.only:
        repo_id = f"{args.org}/vidu-s3-avatar-mini-mlx"
        print(f"\n=== 1. {repo_id} ===")
        comps = [
            build_component("core_video", "Vidu-S3 Avatar Mini (Swift MLX Q4 Folded + T5Gemma Q4 + LightVAE)", True, DEFAULT_S3_DIR, [
                "avatar-mini/backbone/mlx_int4_g64_folded",
                "refiner/avatar/mlx_int4_g64_folded",
                "local/t5gemma-9b-9b-prefixlm-it-encoder-mlx-int4-g64",
                "local/video_vae/vidu_s3_wan22_encoder_bf16.safetensors",
                "lightvae",
                "audio_vae",
                "local/wav2vec",
                "LICENSE", "NOTICE", "NOTICE.upstream", "THIRD_PARTY_NOTICES.md", "licenses",
            ], skip_hash=args.dry_run),
            build_component("audio", "Speech synthesis (MOSS TTS)", True, DEFAULT_S3_DIR, ["tts"], skip_hash=args.dry_run),
            build_component("voice_input", "Voice input (SenseVoice ASR + Silero VAD)", False, DEFAULT_S3_DIR, ["asr", "vad"], skip_hash=args.dry_run),
            build_component("upscale", "Upscaler (NanoVSR 644K 2x/4x)", False, DEFAULT_S3_DIR, ["upscale_models/nanovsr_644k_x4.safetensors"], skip_hash=args.dry_run),
        ]
        all_files = collect_files(DEFAULT_S3_DIR, [
            "avatar-mini/backbone/mlx_int4_g64_folded",
            "refiner/avatar/mlx_int4_g64_folded",
            "local/t5gemma-9b-9b-prefixlm-it-encoder-mlx-int4-g64",
            "local/video_vae/vidu_s3_wan22_encoder_bf16.safetensors",
            "lightvae", "audio_vae", "local/wav2vec", "tts", "asr", "vad",
            "upscale_models/nanovsr_644k_x4.safetensors",
            "LICENSE", "NOTICE", "NOTICE.upstream", "THIRD_PARTY_NOTICES.md", "licenses",
        ])
        readme = (
            "---\ntags:\n- mlx\n- apple-silicon\n- locavatar\n- vidu-s3\n---\n\n"
            "# Vidu-S3 Avatar Mini (Apple Silicon Swift MLX Q4)\n\n"
            "Pre-quantized MLX affine INT4 (`g64`) AdaLN-folded weights + T5Gemma-9B Q4 + LightVAE + DAC + Wav2Vec2 + NanoVSR + MOSS-TTS Nano / SenseVoice / Silero VAD for [LocAvatar macOS](https://github.com/locraftapp/locavatar).\n"
        )
        sha_map = {f["path"]: f["sha256"] for c in comps for f in c["files"]}
        rev = upload_repo(api, repo_id, all_files, readme, sha_map, args.dry_run)
        write_manifest(RES_DIR / "model-manifest-macos-mlx.json", repo=repo_id, revision=rev, variant="mlx-int4-folded", components=comps, dry_run=args.dry_run)

    # 2. SenseNova-Realita H3 MLX
    if "h3" in args.only:
        repo_id = f"{args.org}/h3-realtime-mlx"
        print(f"\n=== 2. {repo_id} ===")
        comps = [
            build_component("h3_dit_nvfp4", "Realita H3 DiT · Swift MLX Q4 (Apple Silicon)", True, DEFAULT_H3_DIR, [
                "diffusion_models/minimax_h3_sensenova_realita_v1_mlx_int4.safetensors",
            ], skip_hash=args.dry_run),
            build_component("h3_text_encoder", "Qwen3-VL-32B (Swift MLX Q4) & Tokenizer", True, DEFAULT_H3_DIR, [
                "text_encoders/qwen3vl_32b_minimax_h3_mlx_int4.safetensors",
                "tokenizer/tokenizer.json",
            ], skip_hash=args.dry_run),
            build_component("h3_vae_core", "H3 Video VAE (FP16) + FAST8 + Audio VAE", True, DEFAULT_H3_DIR, [
                "vae/minimax_h3_video_vae_fp16.safetensors",
                "vae/minimax_h3_video_vae_fast8_bf16.safetensors",
                "vae/minimax_h3_audio_vae_bf16.safetensors",
            ], skip_hash=args.dry_run),
        ]
        all_files = collect_files(DEFAULT_H3_DIR, [
            "diffusion_models/minimax_h3_sensenova_realita_v1_mlx_int4.safetensors",
            "text_encoders/qwen3vl_32b_minimax_h3_mlx_int4.safetensors",
            "tokenizer/tokenizer.json",
            "vae/minimax_h3_video_vae_fp16.safetensors",
            "vae/minimax_h3_video_vae_fast8_bf16.safetensors",
            "vae/minimax_h3_audio_vae_bf16.safetensors",
        ])
        readme = (
            "---\ntags:\n- mlx\n- apple-silicon\n- locavatar\n- sensenova-realita\n- minimax-h3\n---\n\n"
            "# SenseNova-Realita V1.0 H3 (Apple Silicon Swift MLX Q4)\n\n"
            "Pre-quantized MLX affine INT4 (`g64`) DiT + Qwen3-VL-32B MLX Q4 + FAST8 8L ViT Video VAE + 32 kHz Audio VAE for [LocAvatar macOS](https://github.com/locraftapp/locavatar).\n"
        )
        sha_map = {f["path"]: f["sha256"] for c in comps for f in c["files"]}
        rev = upload_repo(api, repo_id, all_files, readme, sha_map, args.dry_run)
        write_manifest(RES_DIR / "h3-model-manifest-macos-mlx.json", repo=repo_id, revision=rev, variant="realita-v1-mlx-int4", components=comps, dry_run=args.dry_run)

    # 3. WearAct-480p MLX
    if "wearact" in args.only:
        repo_id = f"{args.org}/wearact-480p-mlx"
        print(f"\n=== 3. {repo_id} ===")
        wa_files = [
            "wearact-480p-mlx-int4-g64.safetensors",
            "wan22_vae_encoder_bf16.safetensors",
            "lightvae_wan22_64ch_decoder.safetensors",
            "default_cond.safetensors",
        ]
        comps = [
            build_component("wearact_core", "WearAct-480p Swift MLX INT4 + Wan2.2 LightVAE", True, DEFAULT_WA_DIR, wa_files, skip_hash=args.dry_run),
        ]
        all_files = collect_files(DEFAULT_WA_DIR, wa_files)
        readme = (
            "---\ntags:\n- mlx\n- apple-silicon\n- locavatar\n- wearact\n- virtual-try-on\n---\n\n"
            "# WearAct-480p (Apple Silicon Swift MLX INT4)\n\n"
            "Pre-quantized MLX affine INT4 (`g64`, 3.50 GiB) 5B Causal DiT + Wan2.2 VAE Encoder + LightVAE 64-ch Decoder for [LocAvatar macOS](https://github.com/locraftapp/locavatar).\n"
        )
        sha_map = {f["path"]: f["sha256"] for c in comps for f in c["files"]}
        rev = upload_repo(api, repo_id, all_files, readme, sha_map, args.dry_run)
        write_manifest(RES_DIR / "wearact-model-manifest-macos-mlx.json", repo=repo_id, revision=rev, variant="mlx-int4-g64", components=comps, dry_run=args.dry_run)

    # 4. Loxi-Edit MLX
    if "loxi" in args.only:
        repo_id = f"{args.org}/loxi-edit-mlx"
        print(f"\n=== 4. {repo_id} ===")
        lx_files = [
            "loxi_high_mlx_int8_g64.safetensors",
            "loxi_low_mlx_int8_g64.safetensors",
            "lightvaew2_1_bf16.safetensors",
            "wan21_vae_bf16.safetensors",
            "LICENSE",
            "THIRD_PARTY_NOTICES.md",
        ]
        comps = [
            build_component("loxi_core", "Loxi-Edit Swift MLX INT8 + Wan2.1 VAE / LightVAE", True, DEFAULT_LX_DIR, lx_files, skip_hash=args.dry_run),
        ]
        all_files = collect_files(DEFAULT_LX_DIR, lx_files)
        readme = (
            "---\ntags:\n- mlx\n- apple-silicon\n- locavatar\n- loxi-edit\n- character-swap\n---\n\n"
            "# Loxi-Edit (Apple Silicon Swift MLX INT8)\n\n"
            "Pre-quantized MLX affine INT8 (`g64`) High/Low Dual-Expert DiTs + Wan2.1 Full & 24-ch LightVAE for [LocAvatar macOS](https://github.com/locraftapp/locavatar).\n"
        )
        sha_map = {f["path"]: f["sha256"] for c in comps for f in c["files"]}
        rev = upload_repo(api, repo_id, all_files, readme, sha_map, args.dry_run)
        write_manifest(RES_DIR / "loxi-model-manifest-macos-mlx.json", repo=repo_id, revision=rev, variant="mlx-int8-g64", components=comps, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
