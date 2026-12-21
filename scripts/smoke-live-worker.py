"""Offline regression for the real NVIDIA vidu_generate worker (standard library).

Example, from the repository root with FFmpeg and the engine DLLs on PATH:
    python scripts/smoke-live-worker.py --engine build-win/bin/vidu_generate.exe --model-root MODELS

One process, one idle turn and one speech turn. No desktop, network or mock
fallback. An optional new capture directory receives RGB24 and stereo s16le
streams (24 fps, 48 kHz); use them to check identity and lip sync separately.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time


DEMO = Path(__file__).resolve().parents[1] / "assets" / "demo"
FPS = 24
PCM_BYTES = 48000 // FPS * 2 * 2  # stereo, signed 16-bit


def event(stream):
    line = stream.readline(65536)
    if not line.endswith(b"\n"):
        raise EOFError("missing or incomplete worker event (check stderr)")
    msg = json.loads(line)
    if msg.get("event") == "error":
        raise RuntimeError(msg.get("message", "worker error"))
    return msg


def read_turn(stream, width, height, expected, quiet, capture):
    """Consume one worker request with binary framing, media and stage checks."""
    frame_bytes = width * height * 3
    name = "idle" if quiet else "speech"
    video, audio = hashlib.sha256(), hashlib.sha256()
    unique, received, chunks = set(), 0, 0
    audible = False
    start = time.monotonic()
    with ExitStack() as files:
        if capture:
            rgb_out = files.enter_context((capture / (name + ".rgb")).open("xb"))
            pcm_out = files.enter_context((capture / (name + ".pcm")).open("xb"))
        while True:
            msg = event(stream)
            if msg.get("event") == "done":
                break
            if msg.get("event") != "frames":
                raise ValueError("unexpected event: " + str(msg))
            count = msg.get("count")
            if type(count) is not int or not 0 < count <= expected - received:
                raise ValueError("invalid frame count: " + str(count))
            if (msg.get("rgb_bytes") != frame_bytes * count
                    or msg.get("pcm_bytes") != PCM_BYTES * count):
                raise ValueError("invalid RGB/PCM size: " + str(msg))
            for _ in range(count):
                frame = stream.read(frame_bytes)
                if len(frame) != frame_bytes:
                    raise EOFError("truncated RGB frame")
                if frame.count(frame[0]) == frame_bytes:
                    raise ValueError("solid grayscale frame")
                video.update(frame)
                unique.add(hashlib.sha256(frame).digest())
                if capture:
                    rgb_out.write(frame)
            pcm = stream.read(PCM_BYTES * count)
            if len(pcm) != PCM_BYTES * count:
                raise EOFError("truncated PCM block")
            if not received and any(pcm[:PCM_BYTES]):
                raise ValueError("missing one-frame silent audio lead")
            audible |= any(pcm)
            audio.update(pcm)
            if capture:
                pcm_out.write(pcm)
            received += count
            chunks += 1
            if chunks == 1:
                first = time.monotonic() - start
        if received != expected or msg.get("frames") != expected:
            raise ValueError(f"expected {expected} frames, got {received}")
        if len(unique) < 2:
            raise ValueError("all RGB frames are identical")
        if audible == quiet:
            raise ValueError(f"unexpected PCM for {name} turn")
        stages = msg.get("stages", {})
        for key in ("audio_conditioning", "backbone", "refiner_decode_feedback"):
            elapsed = stages.get(key, {}).get("first_pass_seconds", 0)
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError("missing real inference timing: " + key)
        return dict(turn=name, frames=received, unique_frames=len(unique), audible_pcm=audible,
                    chunks=chunks, first_chunk_s=round(first, 3),
                    total_s=round(time.monotonic() - start, 3),
                    rgb_sha256=video.hexdigest(), pcm_sha256=audio.hexdigest(),
                    stages=stages)


def smoke(args):
    width, height = args.avatar_size
    env = os.environ.copy()
    if args.dll_dir:
        env["PATH"] = os.pathsep.join([str(d.resolve()) for d in args.dll_dir]
                                      + [env.get("PATH", "")])
    if args.capture:
        args.capture.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="locavatar-smoke-") as scratch:
        cmd = [str(args.engine.resolve()), "--live-worker",
               "--model-root", str(args.model_root.resolve()),
               "--image", str(args.image.resolve()), "--output", scratch,
               "--avatar-size", str(width), str(height),
               "--prompt", "Locked tripod portrait. Keep the background still."]
        if args.nanovsr:
            cmd += ["--nanovsr", str(args.nanovsr.resolve()), "--upscale", "2"]
            width, height = width * 2, height * 2
        # Inherit stderr: diagnostic messages must never block the protocol pipe.
        start = time.monotonic()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        timer = threading.Timer(args.timeout, proc.kill)
        timer.start()
        try:
            ready = event(proc.stdout)
            if (ready.get("event"), ready.get("fps"), ready.get("width"),
                    ready.get("height")) != ("ready", FPS, width, height):
                raise ValueError("unexpected worker handshake: " + str(ready))
            print(json.dumps(dict(ready, pid=proc.pid,
                                  startup_s=round(time.monotonic() - start, 3))), flush=True)
            turns = []
            for i, quiet in enumerate((True, False), 1):
                req = dict(id=i, seed=42, duration=args.duration, quiet=quiet)
                if not quiet:
                    req["audio"] = str(args.audio.resolve())
                proc.stdin.write((json.dumps(req) + "\n").encode())
                proc.stdin.flush()
                result = read_turn(proc.stdout, width, height,
                                   int(FPS * args.duration), quiet, args.capture)
                print(json.dumps(result), flush=True)
                turns.append(result)
            if turns[0]["rgb_sha256"] == turns[1]["rgb_sha256"]:
                raise ValueError("identical idle and speech video")
            proc.stdin.close()
            if proc.stdout.read(1):
                raise ValueError("unexpected data after last turn")
            if proc.wait() != 0:
                raise RuntimeError("worker exited unsuccessfully")
        except Exception as exc:
            code = proc.poll()
            if time.monotonic() - start >= args.timeout:
                raise TimeoutError(f"worker exceeded {args.timeout}s") from exc
            if code:
                raise RuntimeError(f"worker exit 0x{code & 0xffffffff:08x}: {exc}") from exc
            raise
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            proc.stdin.close()
            proc.stdout.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", required=True, type=Path)
    p.add_argument("--model-root", required=True, type=Path)
    p.add_argument("--avatar-size", nargs=2, type=int, default=(288, 480), metavar=("W", "H"))
    p.add_argument("--image", type=Path, default=DEMO / "avatar_example_image.png")
    p.add_argument("--audio", type=Path, default=DEMO / "avatar_example_audio.wav")
    p.add_argument("--nanovsr", type=Path, help="optional 2x upscaler weights")
    p.add_argument("--duration", type=float, default=1.0, help="seconds per turn")
    p.add_argument("--timeout", type=int, default=900, help="total timeout in seconds")
    p.add_argument("--capture", type=Path, help="new directory for raw RGB/PCM")
    p.add_argument("--dll-dir", type=Path, action="append", help="prepend to child PATH; repeatable")
    a = p.parse_args()
    if not (1 <= a.duration <= 12 and (2 * a.duration).is_integer()):
        p.error("duration must be 1 to 12 seconds in half-second steps")
    if a.timeout <= 0 or any(n <= 0 or n % 32 for n in a.avatar_size):
        p.error("timeout must be positive; dimensions must be positive multiples of 32")
    for path in (a.engine, a.image, a.audio, a.nanovsr):
        if path is not None and not path.is_file():
            p.error("missing file: " + str(path))
    if not a.model_root.is_dir():
        p.error("missing model root: " + str(a.model_root))
    try:
        smoke(a)
    except (OSError, ValueError, RuntimeError, EOFError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print("PASS: idle and speech in one native worker")
    return 0


if __name__ == "__main__":
    sys.exit(main())
