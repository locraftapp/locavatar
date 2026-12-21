#!/usr/bin/env python3
"""LocAvatar --live-worker adapter backed by native `h3_stream_daemon --daemon`.

Defaults to native SenseNova-Realita-V1.0 4-step Renoise + FAST8 VAE (`nvfp4-base`)
with optional real NanoVSR-644k GPU 2x super-resolution for crisp, photorealistic
output matching official SenseNova-Realita quality.

Speaks the exact newline-delimited JSON + raw RGB24 + 48 kHz stereo s16le PCM
protocol expected by `apps/web/server/vidu_live.py`.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from h3_bundle import DEFAULT_H3_MODEL_ROOT, resolve_bundle
from h3_references import prepare as prepare_refs
from h3_run import find_binary
from h3_tokenizer import configure as configure_tokenizer

FPS = 24
PCM_RATE = 48000
PCM_SAMPLES_PER_FRAME = PCM_RATE // FPS  # 2000 stereo frames -> 8000 bytes/frame
PCM_BYTES_PER_FRAME = PCM_SAMPLES_PER_FRAME * 4
MAX_WINDOW_FRAMES = 12  # vidu_live.py enforces 0 < count <= 13

# Official SenseNova-Realita structured [reference generation + audio reuse] prompt template.
# Follows MiniMax-H3 Never-list: never name subtitles/captions/overlays (even to forbid them)
# and never force eye contact/blinks that conflict with veiled/occluded reference portraits.
OFFICIAL_REFA2V_GLOBAL_PROMPT = """subject_definitions:
<Picture 1> serves as the visual and shot-planning reference for [Shot 1], establishing a candid unedited camera portrait of <Subject 1> facing the camera; it is not a literal video frame.
<Subject 1> is defined as the person in <Picture 1>, strictly preserving identical facial features, hair, clothing, headwear, veils, glasses, accessories, and background.
<Audio 1> is the complete source audio reused 1:1 as the target video's complete final audio track; it is a real human speaking clearly.

summary:
[reference generation + audio reuse] An unedited raw camera portrait frames <Subject 1> in the exact fixed composition of <Picture 1> with a completely clear, unobstructed lower frame, maintaining unchanged 1:1 playback of <Audio 1>.

retention_analysis:
<Picture 1> (shot-planning reference for [Shot 1]): fully_preserved - the framing, subject placement, clean unobstructed foreground and lower frame, background, and lighting remain strictly consistent; it is not a literal frame.
<Subject 1> (appears in [Shot 1]): fully_preserved - facial identity, hair, outfit, headwear, veils, glasses, and any covering or accessory remain strictly intact.
<Audio 1>: fully_copy - the entire source signal, including its layers, order, and timing, is the complete unchanged final track, with no sound added, removed, replaced, or redesigned.

detailed_description:
[Shot 1] Static Shot. Unedited raw live camera feed directly from the lens at eye level, with a completely clear, unobstructed lower frame showing only <Subject 1>'s clothing cleanly. <Subject 1> faces the camera with relaxed posture, subtle natural breathing, and accurate lip-sync matching <Audio 1>, while strictly keeping every garment, headwear, veil, accessory, and background element from <Picture 1> completely intact.

overall_soundscape:
The complete synchronized target soundtrack is kept unchanged as the final audio track, preserving the entire original signal with no added, removed, or redesigned sound.

non_diegetic_music:
N/A"""

OFFICIAL_REFA2V_MOTION_PROMPT = (
    "[Shot 1] Static Shot. Unedited raw camera feed with a completely clear, unobstructed lower frame. "
    "<Subject 1> stays in the exact pose and framing of <Picture 1>, strictly keeping all clothing, headwear, veils, and accessories intact, "
    "with subtle breathing and accurate lip-sync matching <Audio 1>."
)

OFFICIAL_IDLE_MOTION_PROMPT = (
    "[Shot 1] Static Shot. Unedited raw camera feed with a completely clear, unobstructed lower frame in silence. "
    "<Subject 1> stays calm and relaxed in the exact pose of <Picture 1>, strictly keeping all headwear, veils, and accessories intact, "
    "with a gently closed mouth, natural breathing, and minimal head movement."
)


def log(msg: str) -> None:
    sys.stderr.write(f"[h3-live-worker] {msg}\n")
    sys.stderr.flush()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def emit_json(obj: dict) -> None:
    sys.stdout.buffer.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
    sys.stdout.buffer.flush()


def decode_audio_tracks(audio_path: Path | None, total_frames: int) -> tuple[np.ndarray, bytes]:
    """Return (planar_32k_f32 [2, S], interleaved_48k_s16le bytes for total_frames)."""
    dur = total_frames / float(FPS)
    s32 = (math.ceil(dur * 32000.0) + 799) // 800 * 800
    planar32 = np.zeros((2, s32), dtype="<f4")
    pcm48_bytes = bytes(total_frames * PCM_BYTES_PER_FRAME)

    if audio_path is None or not audio_path.is_file():
        return planar32, pcm48_bytes

    raw32 = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-i", str(audio_path), "-t", str(dur),
            "-map", "0:a:0", "-ar", "32000", "-ac", "2", "-f", "f32le", "-",
        ]
    )
    arr32 = np.frombuffer(raw32, dtype="<f4").reshape(-1, 2)
    n32 = min(len(arr32), s32)
    if n32 > 0:
        planar32[:, :n32] = arr32[:n32].T

    raw48 = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-i", str(audio_path), "-t", str(dur),
            "-map", "0:a:0", "-ar", str(PCM_RATE), "-ac", "2", "-f", "s16le", "-",
        ]
    )
    need48 = total_frames * PCM_BYTES_PER_FRAME
    if len(raw48) >= need48:
        pcm48_bytes = raw48[:need48]
    else:
        pcm48_bytes = raw48 + bytes(need48 - len(raw48))
    return planar32, pcm48_bytes


class NanoVSRGpuUpscaler:
    """Real NanoVSR-644k CUDA FP16 2x/4x upscaler matching vidu-s3/src/models/nanovsr.cpp."""

    def __init__(self, weights_path: Path, device: str = "cuda:0"):
        import torch
        import torch.nn.functional as F

        self.torch = torch
        self.F = F
        self.device = torch.device(device)
        torch.backends.cudnn.benchmark = True
        st = self._load_st(weights_path)

        def fold_bn(bn_prefix: str, kernel):
            gamma = st[f"{bn_prefix}.weight"]
            std = (st[f"{bn_prefix}.running_var"] + 1e-5).sqrt()
            bias = st[f"{bn_prefix}.bias"] - st[f"{bn_prefix}.running_mean"] * gamma / std
            return kernel * (gamma / std).view(-1, 1, 1, 1), bias

        def fuse_rep(prefix: str):
            k_d, b_d = fold_bn(f"{prefix}.rbr_dense.1", st[f"{prefix}.rbr_dense.0.weight"])
            k_1, b_1 = fold_bn(f"{prefix}.rbr_1x1.1", st[f"{prefix}.rbr_1x1.0.weight"])
            k = k_d + F.pad(k_1, (1, 1, 1, 1))
            b = b_d + b_1
            if f"{prefix}.rbr_identity.weight" in st:
                c = k_d.shape[0]
                eye = torch.eye(c).view(c, c, 1, 1)
                k_i, b_i = fold_bn(f"{prefix}.rbr_identity", F.pad(eye, (1, 1, 1, 1)))
                k = k + k_i
                b = b + b_i
            return (
                k.to(self.device, torch.float16).contiguous(memory_format=torch.channels_last),
                b.to(self.device, torch.float16),
            )

        def conv_wb(prefix: str):
            return (
                st[f"{prefix}.weight"].to(self.device, torch.float16).contiguous(memory_format=torch.channels_last),
                st[f"{prefix}.bias"].to(self.device, torch.float16),
            )

        def fold_rgb_downsample(weight):
            # Exact match to vidu-s3/src/models/nanovsr.cpp:fold_rgb_downsample().
            # Folds 2x2 average pooling + PixelShuffle(2) into conv_last so 2x runs at 2x resolution (4x fewer pixels).
            out_c, in_c = weight.shape[0], weight.shape[1]
            folded = torch.zeros((out_c, in_c, 4, 3, 3), dtype=weight.dtype)
            for py in range(2):
                for px in range(2):
                    for ky in range(3):
                        for kx in range(3):
                            y = py + ky + 1
                            x = px + kx + 1
                            phase = (y % 2) * 2 + (x % 2)
                            folded[:, :, phase, y // 2, x // 2] += 0.25 * weight[:, :, ky, kx]
            return folded.flatten(1, 2)

        self.extract = fuse_rep("feat_extract")
        self.fwd = [fuse_rep(f"forward_net.{i}") for i in range(12)]
        self.bwd = [fuse_rep(f"backward_net.{i}") for i in range(12)]
        self.fusion = conv_wb("fusion")
        self.up1 = conv_wb("upsample1.conv")
        self.up2 = conv_wb("upsample2.conv")
        self.last = conv_wb("conv_last")
        w_last_2x = fold_rgb_downsample(st["conv_last.weight"])
        self.last_2x = (
            w_last_2x.to(self.device, torch.float16).contiguous(memory_format=torch.channels_last),
            st["conv_last.bias"].to(self.device, torch.float16),
        )
        self.p1 = st["upsample1.prelu.weight"].to(self.device, torch.float16)
        self.p2 = st["upsample2.prelu.weight"].to(self.device, torch.float16)
        self.p2_per_phase = self.p2 if self.p2.numel() == 1 else self.p2.repeat_interleave(4)
        self._pinned_out = None

    def _load_st(self, path: Path) -> dict:
        torch = self.torch
        with path.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len))
            data_start = 8 + hdr_len
            out = {}
            for k, meta in hdr.items():
                if k == "__metadata__":
                    continue
                s0, s1 = meta["data_offsets"]
                f.seek(data_start + s0)
                raw = f.read(s1 - s0)
                np_dt = {"F32": np.float32, "F16": np.float16}[meta["dtype"]]
                arr = np.frombuffer(raw, dtype=np_dt).copy().reshape(meta["shape"])
                out[k] = torch.from_numpy(arr).float()
            return out

    def upscale(self, rgb_bytes: bytes, count: int, src_w: int, src_h: int, scale: int) -> bytes:
        torch, F = self.torch, self.F
        dst_h, dst_w = src_h * scale, src_w * scale
        # Read-only zero-copy tensor from bytes (no extra CPU copy, no numpy warning)
        src_cpu = torch.frombuffer(bytearray(rgb_bytes), dtype=torch.uint8).view(count, src_h, src_w, 3)
        if self._pinned_out is None or tuple(self._pinned_out.shape) != (count, dst_h, dst_w, 3):
            self._pinned_out = torch.empty((count, dst_h, dst_w, 3), dtype=torch.uint8, pin_memory=True)

        def conv2d(x, wb):
            w, b = wb
            p = w.shape[2] // 2
            return F.conv2d(x, w, b, padding=p)

        # Process full 17-frame streaming chunks at <=384x704, or 9-frame sub-chunks at >=480x864
        # so peak PyTorch VRAM stays under ~1.2 GiB alongside H3 DiT + MOSS-TTS.
        chunk_len = 17 if (src_w * src_h <= 384 * 704) else 9
        with torch.inference_mode():
            for start in range(0, count, chunk_len):
                end = min(count, start + chunk_len)
                L = end - start
                chunk = src_cpu[start:end].to(self.device, non_blocking=True)
                x = (chunk.permute(0, 3, 1, 2).to(torch.float16) * (1.0 / 255.0)).contiguous(
                    memory_format=torch.channels_last
                )
                del chunk
                feats = F.leaky_relu(conv2d(x, self.extract), 0.1, inplace=True)

                ctx_f = [None] * L
                prev = None
                for i in range(L):
                    h = feats[i : i + 1] if prev is None else feats[i : i + 1] + prev
                    for wb in self.fwd:
                        h = F.leaky_relu(conv2d(h, wb), 0.1, inplace=True)
                    ctx_f[i] = h
                    prev = h
                ctx_b = [None] * L
                prev = None
                for i in range(L - 1, -1, -1):
                    h = feats[i : i + 1] if prev is None else feats[i : i + 1] + prev
                    for wb in self.bwd:
                        h = F.leaky_relu(conv2d(h, wb), 0.1, inplace=True)
                    ctx_b[i] = h
                    prev = h
                del feats, prev

                for i in range(L):
                    joined = torch.cat([ctx_f[i], ctx_b[i]], dim=1)
                    ctx_f[i] = None
                    ctx_b[i] = None
                    h = conv2d(joined, self.fusion)
                    del joined
                    h = F.prelu(F.pixel_shuffle(conv2d(h, self.up1), 2), self.p1)
                    if scale == 2:
                        h = F.prelu(conv2d(h, self.up2), self.p2_per_phase)
                        y = conv2d(h, self.last_2x) + F.interpolate(
                            x[i : i + 1], scale_factor=2, mode="bilinear", align_corners=False
                        )
                    else:
                        h = F.prelu(F.pixel_shuffle(conv2d(h, self.up2), 2), self.p2)
                        y = conv2d(h, self.last) + F.interpolate(
                            x[i : i + 1], scale_factor=scale, mode="bilinear", align_corners=False
                        )
                    del h
                    frame_u8 = (y.clamp_(0.0, 1.0) * 255.0).round().to(torch.uint8)[0].permute(1, 2, 0)
                    del y
                    self._pinned_out[start + i].copy_(frame_u8, non_blocking=False)
                    del frame_u8
                del x, ctx_f, ctx_b
        return memoryview(self._pinned_out.numpy()).tobytes()


def upscale_rgb_bilinear(rgb: bytes, count: int, src_w: int, src_h: int, dst_w: int, dst_h: int) -> bytes:
    if src_w == dst_w and src_h == dst_h:
        return rgb
    stride = src_w * src_h * 3
    out = bytearray(count * dst_w * dst_h * 3)
    dst_stride = dst_w * dst_h * 3
    for i in range(count):
        im = Image.frombytes("RGB", (src_w, src_h), rgb[i * stride : (i + 1) * stride])
        up = im.resize((dst_w, dst_h), Image.Resampling.LANCZOS)
        out[i * dst_stride : (i + 1) * dst_stride] = up.tobytes()
    return bytes(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live-worker", action="store_true", help="Accepted for CLI parity with vidu_generate")
    ap.add_argument("--model-root", type=Path, default=DEFAULT_H3_MODEL_ROOT)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--avatar-size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"), required=True)
    ap.add_argument("--upscale", type=int, default=1)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--daemon-bin", type=Path, default=None)
    # Default to native SenseNova-Realita 4-step Renoise + FAST8 VAE (auto-uses calibrated SM120 SVDQuant-r32 NVFP4 when available)
    ap.add_argument("--h3-variant", default="nvfp4-auto")
    ap.add_argument("--h3-vae", choices=("fast8", "sol24", "full", "auto"), default="fast8")
    ap.add_argument("--h3-lora", default=None)
    ap.add_argument("--h3-steps", type=int, default=4)
    ap.add_argument("--h3-schedule", default="euler")
    ap.add_argument("--h3-sampler", default="renoise")
    ap.add_argument("--h3-video-shift", type=float, default=5.0)
    ap.add_argument("--h3-math-mode", default="auto")
    ap.add_argument("--h3-attention", default="sage-int8")
    ap.add_argument("--force-vae", action="store_true", default=False)
    ap.add_argument("--reuse-last-step-kv", action="store_true", default=False)
    ap.add_argument("--no-reuse-last-step-kv", action="store_true", default=False)
    ap.add_argument("--h3-sink-chunk-num", type=int, default=None)
    ap.add_argument("--nanovsr", type=Path, default=None)
    ap.add_argument("--weight-cache", type=Path, default=None)
    args, _unknown = ap.parse_known_args()

    from tokenizers import Tokenizer

    width, height = int(args.avatar_size[0]), int(args.avatar_size[1])
    if width % 32 != 0 or height % 32 != 0:
        raise ValueError(f"H3 avatar size must be divisible by 32, got {width}x{height}")
    scale = max(1, int(args.upscale))
    out_w, out_h = width * scale, height * scale

    bundle = resolve_bundle(args.model_root, variant=args.h3_variant, lora=args.h3_lora, vae=args.h3_vae)
    math_mode = args.h3_math_mode
    if math_mode == "auto":
        math_mode = "nvfp4" if "nvfp4" in bundle.dit.name.lower() else "int8"

    is_dwd_ckpt = ("dwd" in bundle.dit.name.lower()) or (bundle.lora is not None and "dwd" in bundle.lora.name.lower())
    use_vae = args.force_vae or (not is_dwd_ckpt)
    steps = args.h3_steps
    schedule = args.h3_schedule
    sampler = args.h3_sampler
    video_shift = args.h3_video_shift
    # Auto-adjust schedule defaults cleanly if user explicitly picks nvfp4-dwd
    if is_dwd_ckpt and not args.force_vae and args.h3_sampler == "renoise" and args.h3_steps == 4:
        steps, schedule, sampler, video_shift = 2, "piflow", "euler", 12.0

    # Initialize NanoVSR GPU upscaler when scale in (2, 4) and weights exist
    nanovsr_model = None
    if scale in (2, 4):
        sr_path = args.nanovsr or bundle.nanovsr
        if sr_path and sr_path.is_file():
            try:
                nanovsr_model = NanoVSRGpuUpscaler(sr_path)
                log(f"Loaded NanoVSR-644k GPU {scale}x upscaler from {sr_path.name}")
            except Exception as err:
                log(f"NanoVSR load failed ({err}); falling back to Lanczos resize")

    daemon_bin = args.daemon_bin.resolve() if args.daemon_bin else find_binary("h3_stream_daemon")
    work_dir = args.output.resolve() / "h3-live-session"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Always use SenseNova-Realita's official structured [reference generation + audio reuse] prompt
    tok = configure_tokenizer(Tokenizer.from_file(str(bundle.tokenizer)))
    base_prompt = OFFICIAL_REFA2V_GLOBAL_PROMPT
    if width > height:
        base_prompt = base_prompt.replace("vertical close-up", "horizontal close-up")
    motion_prompt = OFFICIAL_REFA2V_MOTION_PROMPT
    idle_motion_prompt = OFFICIAL_IDLE_MOTION_PROMPT
    if width > height:
        motion_prompt = motion_prompt.replace("vertical close-up", "horizontal close-up")
        idle_motion_prompt = idle_motion_prompt.replace("vertical close-up", "horizontal close-up")

    class RefArgs:
        pass

    ra = RefArgs()
    ra.first_frame = None
    ra.last_frame = None
    ra.reference = [args.image.resolve()]
    ra.reference_video = []
    ra.reference_audio = []
    # Keep reference portrait at full target resolution (avoid pre-blurring 480/512/544 inputs to 262k)
    ra.reference_max_pixels = max(262144, min(width * height, 1032192))
    ra.reference_video_max_pixels = 65536
    ra.reference_audio_duration = 30.0
    ra.width = width
    ra.height = height
    ra.frames = 22 if use_vae else 17
    ra.schedule = schedule
    ra.prompt = base_prompt
    ra.ic = False

    # MiniMax H3 ViT Video VAE (both FP16 and FAST8) uses tile-normalized [-2pi, +2pi] RoPE
    # trained on 16x16 latent tiles (256x256 px, matching the encoder). Larger tiles compress
    # spatial RoPE frequency and cause 16x16 mosaic seams (~6-7.6 dB PSNR drop), whereas
    # tile=16 with async dual-stream FAST8 FP8 overlaps cleanly with DiT at ~31.5 dB PSNR.
    auto_vae_tile = 16

    short_side = min(width, height)
    auto_reuse_kv = (short_side >= 480)
    use_reuse_kv = (not args.no_reuse_last_step_kv) and (args.reuse_last_step_kv or auto_reuse_kv)
    sink_chunk_num = args.h3_sink_chunk_num if args.h3_sink_chunk_num is not None else (0 if short_side >= 480 else 1)

    # Scale DiT GPU weight cache & VRAM reserve safely for 24 GiB (RTX 4090) vs 32 GiB (RTX 5090).
    total_vram_mib = 32768
    try:
        vram_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True, timeout=5, stderr=subprocess.DEVNULL,
        ).strip()
        if vram_out:
            total_vram_mib = int(float(vram_out.splitlines()[0].strip()))
    except Exception:
        pass
    if total_vram_mib <= 25600:
        dit_cache_mib, dit_reserve_mib = 10240, 6144
    else:
        dit_cache_mib, dit_reserve_mib = 12288, 5632

    base_request: dict = {
        "prompt": base_prompt,
        "width": width,
        "height": height,
        "fps": FPS,
        "steps": steps,
        "schedule": schedule,
        "sampler": sampler,
        "video_shift": video_shift,
        "audio_shift": 3.0,
        "pi_max_raw_t": 1.0,
        "pi_final_step_size_scale": 0.5,
        "math_mode": math_mode,
        "attention_backend": args.h3_attention,
        "qwen_weight_loading": "mmap",
        "video_vae_tile_size": auto_vae_tile,
        "reuse_last_step_kv": bool(use_reuse_kv),
        "sink_chunk_num": int(sink_chunk_num),
        "dit_weight_cache_mib": dit_cache_mib,
        "dit_weight_cache_reserve_mib": dit_reserve_mib,
        "mlp_chunk_rows": 1024,
        "force_vae": use_vae,
        "driving_audio": True,
        "stream_chunks": True,
        "skip_disk_rgb": True,
        "condition_cache_dir": str((args.output.resolve() / "h3-condition-cache")),
        "output_dir": str(work_dir),
        "models": bundle.to_engine_models_dict(include_audio_vae=True),
    }
    if bundle.lora is not None:
        base_request["loras"] = [{"path": str(bundle.lora), "strength": 1.0}]

    provenance: dict = {}
    prepare_refs(ra, work_dir, tok, base_request, provenance, sha256_file)
    session_key = hashlib.sha256(
        json.dumps(
            {
                "image": sha256_file(args.image.resolve()),
                "prompt": base_prompt,
                "motion": motion_prompt,
                "dit": str(bundle.dit),
                "lora": str(bundle.lora) if bundle.lora else "",
                "steps": steps,
                "sampler": sampler,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:16]
    base_request["session_cache_key"] = session_key

    log(
        f"Starting {daemon_bin.name}: DiT={bundle.dit.name} ({math_mode}, {steps}-step {schedule}/{sampler}, "
        f"vae={'FAST8' if use_vae else 'DWD'}, attn={args.h3_attention}), {width}x{height} -> {out_w}x{out_h}"
    )
    daemon = subprocess.Popen(
        [str(daemon_bin), "--daemon"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        bufsize=0,
    )
    assert daemon.stdin is not None and daemon.stdout is not None

    daemon.stdin.write(b'{"cmd":"ping"}\n')
    daemon.stdin.flush()
    pong_line = daemon.stdout.readline()
    if not pong_line:
        raise RuntimeError("h3_stream_daemon exited during startup")
    log(f"Daemon ping ok: {pong_line.decode('utf-8', errors='replace').strip()}")

    cancel_lock = threading.Lock()
    cancelled_ids: set[int] = set()
    req_queue: list[dict | None] = []
    req_cond = threading.Condition()

    def stdin_reader() -> None:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "cancel" in msg:
                with cancel_lock:
                    cancelled_ids.add(int(msg["cancel"]))
                continue
            with req_cond:
                req_queue.append(msg)
                req_cond.notify()
        with req_cond:
            req_queue.append(None)
            req_cond.notify()

    reader_thread = threading.Thread(target=stdin_reader, daemon=True)
    reader_thread.start()

    emit_json({"event": "ready", "width": out_w, "height": out_h, "fps": FPS})

    try:
        while True:
            with req_cond:
                while not req_queue:
                    req_cond.wait()
                req = req_queue.pop(0)
            if req is None:
                break

            req_id = int(req.get("id", 0))
            duration = float(req.get("duration", 2.0))
            quiet = bool(req.get("quiet", False))
            seed = int(req.get("seed", 43))
            audio_path = Path(req["audio"]) if req.get("audio") else None

            target_frames = max(1, int(round(duration * FPS)))
            # FAST8 VAE requires 17*k + 5 (>= 22); DWD requires 17*k (>= 17)
            if use_vae:
                h3_frames = max(22, ((max(0, target_frames - 5) + 16) // 17) * 17 + 5)
            else:
                h3_frames = max(17, ((target_frames + 16) // 17) * 17)

            t0 = time.monotonic()
            planar32, pcm48_bytes = decode_audio_tracks(None if quiet else audio_path, h3_frames)
            pcm_file = work_dir / f"turn_{req_id}.pcm.f32"
            pcm_file.write_bytes(planar32.tobytes())

            turn_req = dict(base_request)
            turn_req["frames"] = h3_frames
            turn_req["seed"] = seed
            turn_req["source_audio_pcm"] = str(pcm_file)
            active_motion = idle_motion_prompt if quiet else motion_prompt
            turn_req["motion_prompt"] = active_motion
            turn_req["motion_tokens"] = tok.encode(active_motion, add_special_tokens=False).ids

            daemon.stdin.write((json.dumps({"cmd": "run_request", "request": turn_req}) + "\n").encode("utf-8"))
            daemon.stdin.flush()

            sent_frames = 0
            was_cancelled = False
            src_frame_bytes = width * height * 3

            while True:
                ev_line = daemon.stdout.readline()
                if not ev_line:
                    raise RuntimeError("h3_stream_daemon terminated unexpectedly")
                ev = json.loads(ev_line.decode("utf-8"))
                ev_type = ev.get("event")
                if ev_type == "chunk":
                    rgb_bytes_len = int(ev["rgb_bytes"])
                    chunk_frames = int(ev["frames"])
                    buf = bytearray(rgb_bytes_len)
                    mv = memoryview(buf)
                    got = 0
                    while got < rgb_bytes_len:
                        n = daemon.stdout.readinto(mv[got:])
                        if not n:
                            raise RuntimeError("Unexpected EOF reading chunk RGB from h3_stream_daemon")
                        got += n
                    chunk_rgb = bytes(buf)

                    with cancel_lock:
                        if req_id in cancelled_ids:
                            was_cancelled = True

                    if was_cancelled or sent_frames >= target_frames:
                        continue

                    usable = min(chunk_frames, target_frames - sent_frames)
                    usable_rgb = chunk_rgb[: usable * src_frame_bytes]
                    if scale > 1:
                        if nanovsr_model is not None:
                            usable_rgb = nanovsr_model.upscale(usable_rgb, usable, width, height, scale)
                        else:
                            usable_rgb = upscale_rgb_bilinear(usable_rgb, usable, width, height, out_w, out_h)

                    out_frame_bytes = out_w * out_h * 3
                    offset = 0
                    while offset < usable:
                        take = min(MAX_WINDOW_FRAMES, usable - offset)
                        sub_rgb = usable_rgb[offset * out_frame_bytes : (offset + take) * out_frame_bytes]
                        pcm_start = (sent_frames + offset) * PCM_BYTES_PER_FRAME
                        sub_pcm = pcm48_bytes[pcm_start : pcm_start + take * PCM_BYTES_PER_FRAME]
                        emit_json({
                            "event": "frames",
                            "count": take,
                            "rgb_bytes": len(sub_rgb),
                            "pcm_bytes": len(sub_pcm),
                        })
                        sys.stdout.buffer.write(sub_rgb)
                        sys.stdout.buffer.write(sub_pcm)
                        sys.stdout.buffer.flush()
                        offset += take
                    sent_frames += usable
                elif ev_type == "done" or ev.get("status") == "streaming_complete":
                    break
                else:
                    log(f"Unexpected daemon message: {ev}")

            with contextlib.suppress(OSError):
                pcm_file.unlink()

            elapsed = time.monotonic() - t0
            if was_cancelled:
                emit_json({"event": "cancelled", "frames": sent_frames})
            else:
                emit_json({"event": "done", "frames": sent_frames, "seconds": round(elapsed, 3)})
    except Exception as exc:
        log(f"Fatal error: {exc}")
        emit_json({"event": "error", "message": str(exc)})
        sys.exit(1)
    finally:
        try:
            daemon.stdin.write(b'{"cmd":"quit"}\n')
            daemon.stdin.flush()
            daemon.wait(timeout=5)
        except Exception:
            daemon.kill()


if __name__ == "__main__":
    main()
