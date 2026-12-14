"""Local WebRTC bridge for the native Vidu Avatar live worker."""

import argparse
import asyncio
import contextlib
import datetime
import io
import json
import logging
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
import wave
from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import onnxruntime
from aiohttp import web
from aiortc import AudioStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from aiortc.mediastreams import MediaStreamError
from yarl import URL

import vidu_live_asr as asr_engine
import vidu_live_portrait as portraits
import vidu_live_tts as tts
from vidu_live_llm import DialogueConfig, DialogueError

FPS = 24
RATE = 48000
SAMPLES = RATE // FPS
WINDOW_FRAMES = FPS // 2
START_LEAD_FRAMES = 4
NATIVE_AUDIO_LEAD_FRAMES = 1
ASR_RATE = 16000
MAX_CLONE_AUDIO_BYTES = 20 * 1024 * 1024
class Geometry:
    """Size of the frames the worker streams, fixed for as long as a worker lives.

    The portrait and the chosen avatar size decide it, so it changes whenever the worker
    is restarted for a new portrait. The media paths read it per frame rather than
    capturing it, so a restart cannot leave a track reshaping to a stale size.
    """

    __slots__ = ("width", "height")

    def __init__(self, width, height):
        self.width, self.height = width, height


GEOMETRY = Geometry(960, 1600)
SILENT = bytes(SAMPLES * 4)
# Clip boundaries (idle <-> reply, acknowledgement -> reply, idle loop seams) blend over this many frames.
CROSSFADE_FRAMES = 5
IDLE_SEEDS = (43, 44, 45)
IDLE_SECONDS = 3
# Used until the worker has reported real window intervals.
DEFAULT_WINDOW_INTERVAL = 0.65
# Silence that ends an utterance. Silero VAD separates pauses from speech well enough to end turns sooner.
ENDPOINT_SILENCE = {"silero": 0.4, "energy": 0.55}
# Ask the LLM before the endpoint once the partial transcript has been quiet this long.
SPECULATE_SILENCE = 0.2
VAD_CHUNK = 512
VAD_CONTEXT = 64
LOG = logging.getLogger("vidu-live")
LANGUAGES = {
    "zh": "你好，我是洛洛。今天想聊点什么？",
    "en": "Hi, I'm Lola. What would you like to talk about?",
}
DIALOGUE_PROMPTS = {
    "zh": "你叫洛洛，是正在和用户语音聊天的数字人。你的回答会被直接朗读出来。"
          "收到用户的话后立刻开口回答，不要思考、分析或复述问题。"
          "只说你要讲的那一句话：口语化的中文，尽量不超过十五个字，语气自然随和。"
          "参考前面的聊天，容忍语音识别的口误或重复。"
          "不要输出思考过程、心理活动、括号里的旁白、Markdown、表情或动作描写。不要声称做了外部操作。",
    "en": "You are Lola, an avatar chatting aloud with the user. Your answer is read out loud as is. "
          "Reply the moment you get the user's words: do not think, analyse, or restate the question. "
          "Say only the sentence you would speak, in casual spoken English, at most twelve words. "
          "Use context and tolerate speech recognition mistakes. "
          "Never output reasoning, inner monologue, parenthetical asides, stage directions, Markdown, "
          "emojis, or claims of external actions.",
}
FALLBACKS = {"zh": "你能多说一点吗？", "en": "Could you tell me a little more?"}
CAPABILITIES = {
    "zh": "我可以陪你聊天，也能帮你想点子。",
    "en": "I can chat, brainstorm ideas, or help you think things through.",
}
NAMES = {"zh": "我叫洛洛，是通过本地显卡生成的数字人。", "en": "I'm Lola, an avatar generated on a local graphics card."}
HELLOS = {"zh": "你好，很高兴见到你。", "en": "Hi, it's nice to see you."}
THANKS = {"zh": "不客气。", "en": "You're welcome."}
# Pre-rendered replies play without waiting for the GPU.
QUICK_REPLIES = (CAPABILITIES, FALLBACKS, NAMES, HELLOS, THANKS)
# Played right after the endpoint while an uncached reply renders.
ACKNOWLEDGEMENTS = {"zh": ("嗯，我想想。", "嗯，让我想一想。"), "en": ("Hmm, let me think.", "Okay, one moment.")}


def reply_plan(text, language):
    compact = re.sub(r"[^\w\u4e00-\u9fff]", "", text.lower())
    if language == "zh":
        compact = re.sub(r"^(?:洛洛|落落|珞珞|洛罗|罗罗)", "", compact)
        if re.fullmatch(r"你+们?(?:能|会|可以)?(?:做什么|干什么|做些什么|帮我做什么)(?:呀|啊|呢|吗)?", compact):
            return "capabilities", CAPABILITIES[language]
        if any(phrase in compact for phrase in ("你是谁", "你的名字", "叫什么", "介绍自己")):
            return "name", NAMES[language]
        if any(phrase in compact for phrase in ("几点", "什么时间")):
            now = datetime.datetime.now()
            return "time", f"现在是{now.hour}点{now.minute}分。"
        if compact in ("你好", "您好", "嗨", "哈喽"):
            return "hello", HELLOS[language]
        if compact in ("谢谢", "谢谢你", "感谢"):
            return "thanks", THANKS[language]
        return None
    if compact in ("whatcanyoudo", "howcanyouhelp", "whatcanyouhelpwith"):
        return "capabilities", CAPABILITIES[language]
    if any(phrase in compact for phrase in ("whatsyourname", "whatisyourname", "whoareyou", "introduceyourself")):
        return "name", NAMES[language]
    if any(phrase in compact for phrase in ("whattime", "currenttime")):
        now = datetime.datetime.now()
        return "time", f"It's {now:%I:%M %p}."
    if compact in ("hi", "hello", "heythere", "helloagain"):
        return "hello", HELLOS[language]
    if compact in ("thanks", "thankyou"):
        return "thanks", THANKS[language]
    return None


def load_env(path):
    """Read KEY=VALUE lines from an optional .env file. Quotes are stripped; the environment wins."""
    values = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            value = value.strip()
            if len(value) > 1 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            values[key.strip()] = value
    return {key: os.environ.get(key, value) for key, value in values.items()}


def comparable(text):
    return re.sub(r"[^\w一-鿿]", "", text.lower())


def blend(outgoing, incoming, weight):
    """Mix two RGB frames using smooth cosine easing; weight is the share of the incoming frame."""
    w = 0.5 * (1.0 - math.cos(math.pi * max(0.0, min(1.0, weight))))
    start = np.frombuffer(outgoing, np.uint8).astype(np.float32)
    end = np.frombuffer(incoming, np.uint8).astype(np.float32)
    return (start + (end - start) * w + 0.5).astype(np.uint8).tobytes()


def pingpong_loop(clip):
    """Turn a single quiet clip into a mathematically seamless forward+reverse idle loop.

    For RefA2V engines (like SenseNova-Realita H3) where distinct random seeds can shift
    head pose/framing/lighting slightly, stitching multiple seeds with a short crossfade
    causes a visible ~3-5s repaint/flash. Playing one calm clip forward then backward
    keeps every adjacent frame pair strictly 1 natural video frame apart (0 seam jump).
    """
    if len(clip) <= 2:
        return [(rgb, SILENT) for rgb, _ in clip]
    forward = [(rgb, SILENT) for rgb, _ in clip]
    reverse = [(rgb, SILENT) for rgb, _ in clip[-2:0:-1]]
    return forward + reverse


def crossfade_loop(clips):
    """Join silent clips into one seamless loop, overlapping each seam (including the wrap) by CROSSFADE_FRAMES."""
    loop = []
    for index, clip in enumerate(clips):
        following = clips[(index + 1) % len(clips)]
        loop.extend(clip[CROSSFADE_FRAMES:len(clip) - CROSSFADE_FRAMES])
        loop.extend((blend(clip[len(clip) - CROSSFADE_FRAMES + step][0], following[step][0], (step + 1) / (CROSSFADE_FRAMES + 1)),
                     SILENT) for step in range(CROSSFADE_FRAMES))
    return loop


class SileroVad:
    """Streaming Silero VAD v5 (ONNX) with speech/silence hysteresis."""

    def __init__(self, session):
        self.session = session
        self.state = np.zeros((2, 1, 128), np.float32)
        self.context = np.zeros((1, VAD_CONTEXT), np.float32)
        self.pending = np.zeros(0, np.float32)
        self.speech = False

    def __call__(self, samples):
        self.pending = np.concatenate([self.pending, samples.astype(np.float32) / 32768])
        while len(self.pending) >= VAD_CHUNK:
            chunk = np.concatenate([self.context, self.pending[None, :VAD_CHUNK]], 1)
            self.pending = self.pending[VAD_CHUNK:]
            probability, self.state = self.session.run(None, {
                "input": chunk, "state": self.state, "sr": np.array(ASR_RATE, dtype=np.int64)})
            self.context = chunk[:, -VAD_CONTEXT:]
            probability = float(probability[0, 0])
            self.speech = probability > (0.35 if self.speech else 0.5)
        return self.speech


def detect_gpu_profile(engine_path):
    """Select native worker cache flags and default portrait size for the local GPU."""
    info = {}
    validator = Path(engine_path).with_name("vidu_validate")
    if validator.is_file():
        try:
            proc = subprocess.run([str(validator), "--probe"], capture_output=True, text=True, timeout=10)
            if proc.returncode == 0 and proc.stdout.strip():
                info = json.loads(proc.stdout.strip())
        except Exception as error:
            LOG.debug("vidu_validate --probe failed: %s", error)
    if not info:
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=compute_cap,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
                major, minor = (int(x) for x in parts[0].split(".")[:2])
                info = {
                    "compute_major": major,
                    "compute_minor": minor,
                    "total_vram_bytes": int(float(parts[1])) * 1024 * 1024,
                    "mxfp8_supported": False,
                }
        except Exception as error:
            LOG.debug("nvidia-smi probe failed: %s", error)

    major = int(info.get("compute_major", 0))
    minor = int(info.get("compute_minor", 0))
    vram_gib = info.get("total_vram_bytes", 0) / (1024 ** 3)
    mxfp8 = bool(info.get("mxfp8_supported", False))

    # Never pass --cache-text-bf16 to --live-worker: it encodes two fixed prompts once at
    # startup and discards T5Gemma, so BF16 text caching only causes a ~17 GiB startup VRAM spike.
    if mxfp8 and vram_gib >= 28.0:
        flags = ["--cache-backbone-mxfp8", "--cache-refiner-mxfp8", "--sage-attention", "all"]
        default_size = portraits.DEFAULT_SIZE
    elif major >= 8 and vram_gib >= 20.0:
        # On 24 GiB GPUs (RTX 4090 / 3090), omit --cache-backbone-bf16 (~14 GiB) in --live-worker:
        # packed INT4 Backbone + packed INT8 Refiner (~15 GiB total) stays hot in HBM without PCIe
        # Unified Memory thrashing, ~2x faster (288x2 ~24.5 fps, 384x2 ~15.6 fps).
        flags = ["--sage-attention", "all"]
        default_size = "288x2"
    elif major > 0 and major < 8:
        flags = ["--fast-math"]
        default_size = "288x2"
    else:
        flags = ["--sage-attention", "all"] if major >= 8 else []
        default_size = "288x2"

    return {
        "compute": f"sm_{major}{minor}" if major else "unknown",
        "vram_gib": round(vram_gib, 1),
        "mxfp8_supported": mxfp8,
        "flags": flags,
        "default_size": default_size,
    }


class NativeWorker:
    def __init__(self, config):
        self.config = config
        self.process = None
        self.lock = asyncio.Lock()
        self.request_id = 0
        self.owner = None
        self.gap_history = deque(maxlen=6)

    def gap_profile(self, first, count):
        """Expected gaps before windows first+1 .. first+count, the slowest seen at each position in recent requests.

        The first gap is consistently longer than the rest, so gaps are tracked per position; positions past the end
        of a recorded request reuse its last gap.
        """
        if not self.gap_history:
            return [DEFAULT_WINDOW_INTERVAL] * count
        return [max(gaps[min(index, len(gaps) - 1)] for gaps in self.gap_history) for index in range(first, first + count)]

    def cancel(self, owner):
        """Stop the active request of this owner at the worker's next 0.5 s chunk."""
        if owner is not None and self.owner is owner and self.process is not None and self.process.returncode is None:
            self.process.stdin.write((json.dumps({"cancel": self.request_id}) + "\n").encode())

    async def start(self, portrait, width, height, scale, engine_type=None):
        config = self.config
        engine_type = engine_type or getattr(config, "engine_type", "h3")
        if engine_type == "h3":
            h3_worker = Path(__file__).resolve().parents[3] / "engines/nvidia/h3/scripts/h3_live_worker.py"
            h3_models = getattr(config, "h3_models", None) or config.models
            h3_bin = getattr(config, "h3_engine", None) or config.engine
            command = [
                sys.executable, str(h3_worker), "--live-worker",
                "--daemon-bin", str(h3_bin),
                "--model-root", str(h3_models),
                "--image", str(portrait),
                "--avatar-size", str(width), str(height),
                "--upscale", str(scale),
                "--output", str(config.work),
                "--h3-variant", getattr(config, "h3_variant", "nvfp4-base"),
                "--h3-attention", getattr(config, "h3_attention", "sage-int8"),
            ]
            if getattr(config, "h3_lora", None):
                command += ["--h3-lora", str(config.h3_lora)]
            command += ["--prompt",
                        "Locked tripod portrait. Keep the face centered at a constant size and the background still. "
                        "Relaxed posture, with very small head movements, natural blinks and subtle breathing."]
        elif engine_type == "flashhead":
            fh_worker = Path(__file__).resolve().parents[3] / "engines/nvidia/flashhead/scripts/flashhead_live_worker.py"
            fh_models = getattr(config, "flashhead_models", None)
            command = [
                sys.executable, str(fh_worker), "--live-worker",
                "--image", str(portrait),
                "--avatar-size", str(width), str(height),
                "--upscale", str(scale),
                "--output", str(config.work),
                "--s3-models", str(config.models),
            ]
            if fh_models is not None:
                command += ["--model-root", str(fh_models)]
            if getattr(config, "wav2vec_dir", None):
                command += ["--wav2vec-dir", str(config.wav2vec_dir)]
            if getattr(config, "flashhead_fp8", False):
                command += ["--fp8"]
            if getattr(config, "flashhead_no_compile", False):
                command += ["--no-compile"]
        else:
            s3_bin = getattr(config, "s3_engine", None) or config.engine
            weights = config.models / "upscale_models/nanovsr_644k_x4.safetensors"
            upscale = ["--nanovsr", str(weights), "--upscale", str(scale)] if scale > 1 else []
            cache_args = ["--weight-cache", str(config.weight_cache)] if getattr(config, "weight_cache", None) else []
            engine_flags = getattr(config, "engine_flags", ["--cache-backbone-bf16", "--sage-attention", "all"])
            command = [str(s3_bin), "--live-worker", "--model-root", str(config.models), "--image", str(portrait),
                       "--avatar-size", str(width), str(height), *upscale, "--output", str(config.work),
                       *cache_args, *engine_flags, "--prompt",
                       "Locked tripod portrait. Keep the face centered at a constant size and the background still. "
                       "Relaxed posture, with very small head movements, natural blinks and subtle breathing."]
        with (config.work / "native.log").open("ab", buffering=0) as log:
            self.process = await asyncio.create_subprocess_exec(
                *command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=log,
                env={**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
            )
        ready = await asyncio.wait_for(self.message(), 360)
        if (ready.get("event"), ready.get("fps")) != ("ready", FPS) or \
                (ready.get("width"), ready.get("height")) != (width * scale, height * scale):
            raise RuntimeError(f"Unexpected {engine_type} worker configuration")
        GEOMETRY.width, GEOMETRY.height = ready["width"], ready["height"]

    async def message(self):
        line = await self.process.stdout.readline()
        if not line:
            raise RuntimeError("Vidu worker exited. See native.log in the work directory.")
        return json.loads(line)

    async def generate(self, *, duration, audio=None, seed=42, receive, started=None, owner=None):
        async with self.lock:
            self.request_id += 1
            self.owner = owner
            try:
                return await self.exchange(duration, audio, seed, receive, started)
            finally:
                self.owner = None

    async def exchange(self, duration, audio, seed, receive, started):
        request = {"id": self.request_id, "duration": duration, "quiet": audio is None, "seed": seed}
        if audio is not None:
            request["audio"] = str(audio)
        self.process.stdin.write((json.dumps(request) + "\n").encode())
        await self.process.stdin.drain()
        if started:
            started(round(duration * FPS))
        previous, gaps = None, []
        while True:
            message = await self.message()
            if message["event"] == "error":
                raise RuntimeError(message["message"])
            if message["event"] in ("done", "cancelled"):
                if gaps and message["event"] == "done":
                    self.gap_history.append(gaps)
                    message["window_gaps"] = [round(gap, 3) for gap in gaps]
                return message
            now = time.monotonic()
            if previous is not None:
                gaps.append(now - previous)
            previous = now
            count = message.get("count", 0)
            frame_bytes = GEOMETRY.width * GEOMETRY.height * 3
            if message["event"] != "frames" or not 0 < count <= 13 or message["rgb_bytes"] != count * frame_bytes or message["pcm_bytes"] != count * len(SILENT):
                raise RuntimeError("Invalid Vidu media window")
            rgb = memoryview(await self.process.stdout.readexactly(message["rgb_bytes"]))
            pcm = memoryview(await self.process.stdout.readexactly(message["pcm_bytes"]))
            receive([(rgb[index * frame_bytes:(index + 1) * frame_bytes], pcm[index * len(SILENT):(index + 1) * len(SILENT)])
                     for index in range(count)])

    async def close(self):
        if self.process is not None and self.process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                self.process.kill()
            await self.process.wait()


class Playback:
    def __init__(self, idle):
        self.idle = idle
        self.origin = time.monotonic() + 0.15
        self.timeline = {}
        self.tail = 0
        self.held_frame = None
        # After a clip ends (or is cut), its last picture fades into the idle loop: (first index, rgb).
        self.fade_from = None
        self.fades = {}

    def current(self):
        return max(0, int((time.monotonic() - self.origin) * FPS))

    def busy(self):
        # interrupt() leaves tail one frame ahead of the playhead without queuing anything.
        return self.tail > self.current() + 1

    def append(self, frames, *, continuation=False, lead=START_LEAD_FRAMES):
        now = self.current()
        start = max(self.tail, now + (1 if continuation else lead))
        gap = start - self.tail if continuation else 0
        if gap and self.held_frame is not None:
            for index in range(self.tail, start):
                self.timeline[index] = self.held_frame
        if not continuation:
            # A new clip starts from whatever would be on screen (idle or a fading clip) and blends in.
            frames = [(blend(self.visible(start + step)[0], rgb, (step + 1) / (CROSSFADE_FRAMES + 1)), pcm)
                      if step < CROSSFADE_FRAMES else (rgb, pcm) for step, (rgb, pcm) in enumerate(frames)]
        self.tail = start
        for frame in frames:
            self.timeline[self.tail] = frame
            self.tail += 1
        if frames:
            self.fade_from, self.fades = (self.tail, frames[-1][0]), {}
        return start, gap

    def interrupt(self):
        current = self.current()
        cut = self.tail > current + 1 or self.held_frame is not None
        shown = self.visible(current)[0]
        for index in tuple(self.timeline):
            if index >= current + 1:
                del self.timeline[index]
        self.tail = current + 1
        self.held_frame = None
        if cut:
            self.fade_from, self.fades = (self.tail, shown), {}

    def visible(self, index):
        if self.held_frame is not None and index >= self.tail:
            return self.held_frame
        if index in self.timeline:
            return self.timeline[index]
        idle = self.idle[index % len(self.idle)]
        if self.fade_from is not None and 0 <= index - self.fade_from[0] < CROSSFADE_FRAMES:
            if index not in self.fades:
                weight = (index - self.fade_from[0] + 1) / (CROSSFADE_FRAMES + 1)
                self.fades[index] = (blend(self.fade_from[1], idle[0], weight), idle[1])
            return self.fades[index]
        return idle

    def frame(self, index):
        for old in tuple(self.timeline):
            if old < index - 12:
                del self.timeline[old]
        return self.visible(index)

    async def pace(self, position):
        await asyncio.sleep(max(0, self.origin + position - time.monotonic()))


class LiveVideo(VideoStreamTrack):
    def __init__(self, playback):
        super().__init__()
        self.playback = playback
        self.index = 0

    async def recv(self):
        await self.playback.pace(self.index / FPS)
        self.index = max(self.index, self.playback.current() - 1)
        rgb, _ = self.playback.frame(self.index)
        frame = av.VideoFrame.from_ndarray(
            np.frombuffer(rgb, dtype=np.uint8).reshape(GEOMETRY.height, GEOMETRY.width, 3), format="rgb24")
        frame.pts = self.index
        frame.time_base = Fraction(1, FPS)
        self.index += 1
        return frame


class LiveAudio(AudioStreamTrack):
    def __init__(self, playback):
        super().__init__()
        self.playback = playback
        self.index = 0

    async def recv(self):
        await self.playback.pace(self.index / FPS)
        self.index = max(self.index, self.playback.current() - 1)
        _, pcm = self.playback.frame(self.index)
        frame = av.AudioFrame(format="s16", layout="stereo", samples=SAMPLES)
        frame.planes[0].update(pcm)
        frame.sample_rate = RATE
        frame.pts = self.index * SAMPLES
        frame.time_base = Fraction(1, RATE)
        self.index += 1
        return frame


class LiveMp4:
    def __init__(self):
        self.pending = bytearray()
        self.container = av.open(self, "w", format="mp4", options={
            "movflags": "empty_moov+default_base_moof+frag_keyframe", "frag_duration": "166667", "flush_packets": "1",
        })
        self.video = self.container.add_stream("libx264", rate=FPS, options={
            "preset": "ultrafast", "tune": "zerolatency", "profile": "baseline", "level": "3.1",
        })
        self.video.width, self.video.height, self.video.pix_fmt = GEOMETRY.width, GEOMETRY.height, "yuv420p"
        self.video.bit_rate, self.video.gop_size, self.video.thread_count = 2_100_000, FPS, 2
        self.audio = self.container.add_stream("aac", rate=RATE)
        self.audio.layout, self.audio.bit_rate = "stereo", 96_000
        self.container.start_encoding()

    def write(self, data):
        self.pending.extend(data)
        return len(data)

    def drain(self):
        data = bytes(self.pending)
        self.pending.clear()
        return data

    def encode(self, index, rgb, pcm):
        video = av.VideoFrame.from_ndarray(
            np.frombuffer(rgb, dtype=np.uint8).reshape(GEOMETRY.height, GEOMETRY.width, 3), format="rgb24")
        video.pts, video.time_base = index, Fraction(1, FPS)
        audio = av.AudioFrame(format="s16", layout="stereo", samples=SAMPLES)
        audio.planes[0].update(pcm)
        audio.sample_rate = RATE
        audio.pts, audio.time_base = index * SAMPLES, Fraction(1, RATE)
        for packet in (*self.video.encode(video), *self.audio.encode(audio)):
            self.container.mux(packet)
        return self.drain()


async def track_frames(track):
    while True:
        try:
            yield await track.recv()
        except MediaStreamError:
            break


@dataclass
class Turn:
    number: int
    endpoint: float = 0
    speech_end: float = 0
    audio_start: float = 0
    transcript: str = ""
    time_generated: float = 0
    render_started: float = 0
    last_window_at: float = 0
    windows: int = 0
    expected_frames: int = 0
    received_frames: int = 0
    underrun_frames: int = 0
    frames_at_start: int = 0
    candidate: tuple | None = None
    plan: tuple | None = None
    accepted: bool = False
    stale: bool = False
    done: bool = False
    cached: bool = False
    frames: list = field(default_factory=list)
    # Transcript sent to the LLM before the endpoint, and the task computing its reply.
    speculation: str = ""
    reply_task: asyncio.Task | None = None


class Session:
    def __init__(self, service, language, *, socket=None, dialogue=None):
        self.service = service
        self.language = language
        self.peer = RTCPeerConnection(RTCConfiguration(iceServers=[])) if socket is None else None
        self.socket = socket
        self.events = deque(maxlen=64)
        self.playback = Playback(service.idle)
        self.channel = None
        self.recording = False
        self.current_turn = None
        self.turn_count = 0
        self.tasks = set()
        self.closed = False
        self.history = deque(maxlen=6)
        self.dialogue = dialogue
        self.acknowledgements = 0
        vad = service.vad
        self.vad = SileroVad(vad) if vad is not None else None
        self.endpoint_silence = ENDPOINT_SILENCE["silero" if vad is not None else "energy"]

    def send(self, stage, **data):
        if self.closed:
            return
        event = json.dumps({"stage": stage, **data}, ensure_ascii=False)
        if self.socket is not None:
            self.events.append(event)
        elif self.channel and self.channel.readyState == "open":
            self.channel.send(event)

    def introduce(self):
        self.playback.append(self.service.intro[self.language])
        self.send("intro")
        self.spawn(self.wait_until_idle(self.playback.tail, None))

    def spawn(self, coroutine):
        task = asyncio.create_task(coroutine)
        self.tasks.add(task)

        def finish(completed):
            self.tasks.discard(completed)
            if not completed.cancelled() and completed.exception() is not None:
                LOG.error("Avatar session task failed", exc_info=completed.exception())
                self.send("error", message=str(completed.exception()))

        task.add_done_callback(finish)
        return task

    async def wait_until_idle(self, tail, turn):
        await self.playback.pace(tail / FPS)
        if self.current_turn is turn and self.playback.tail == tail:
            self.send("idle")

    def startup_delay(self, turn, remaining):
        """Shortest wait before starting a partly rendered reply so that no later window arrives too late."""
        arrival = turn.last_window_at - time.monotonic()
        media, delay = len(turn.frames) / FPS, 0
        for gap in self.service.worker.gap_profile(turn.windows - 1, remaining):
            arrival += gap * 1.1
            delay = max(delay, arrival + 0.12 - media)
            media += WINDOW_FRAMES / FPS
        return delay

    def release(self, turn):
        if self.closed or turn.stale or not turn.accepted or not turn.frames:
            return
        first = not turn.frames_at_start
        lead = START_LEAD_FRAMES
        if first:
            remaining = math.ceil((turn.expected_frames - turn.received_frames) / WINDOW_FRAMES)
            if remaining > 0 and not turn.done:
                lead = max(lead, math.ceil(self.startup_delay(turn, remaining) * FPS))
            turn.frames_at_start = len(turn.frames)
        start, gap = self.playback.append(turn.frames, continuation=not first, lead=lead)
        turn.underrun_frames += gap
        self.playback.held_frame = (turn.frames[-1][0], SILENT)
        turn.frames.clear()
        if first:
            self.history.extend(({"role": "user", "content": turn.transcript},
                                 {"role": "assistant", "content": turn.plan[1]}))
            media_time = start / FPS + turn.audio_start
            scheduled = self.playback.origin + media_time
            self.send("speaking", reply=turn.plan[1], queued_ms=round((time.monotonic() - turn.endpoint) * 1000),
                      scheduled_wait_ms=round((scheduled - turn.speech_end) * 1000), reply_media_time=media_time,
                      turn=turn.number,
                      buffered_frames=turn.frames_at_start, total_frames=turn.expected_frames, cached=turn.cached)
        if turn.received_frames >= turn.expected_frames or turn.done:
            self.playback.held_frame = None
            self.spawn(self.wait_until_idle(self.playback.tail, turn))

    async def render(self, turn):
        def started(expected_frames, audio_start, tts_ms):
            turn.expected_frames = expected_frames
            turn.audio_start = audio_start
            turn.render_started = time.monotonic()
            if not turn.stale:
                self.send("generating", turn=turn.number, tts_ms=tts_ms, speculative=not turn.accepted)

        def receive(frames):
            if self.closed or turn.stale:
                return
            now = time.monotonic()
            if not turn.time_generated:
                turn.time_generated = now
                self.send("generated", turn=turn.number, before_endpoint=not bool(turn.endpoint),
                          first_window_ms=round((now - turn.render_started) * 1000))
            turn.last_window_at = now
            turn.windows += 1
            turn.received_frames += len(frames)
            turn.frames.extend(frames)
            self.release(turn)

        cached = self.service.quick_replies.get((self.language, turn.plan[1]))
        if cached:
            if self.closed or turn.stale:
                return
            turn.frames, turn.audio_start = list(cached[0]), cached[1]
            turn.received_frames = turn.expected_frames = len(turn.frames)
            turn.cached = turn.done = True
            self.send("rendered", turn=turn.number, tts_ms=0, vidu_ms=0, underrun_frames=0)
            self.release(turn)
            return

        try:
            async with self.service.turn_lock:
                if self.closed or turn.stale:
                    return
                result = await self.service.render_speech(self.language, turn.plan[1], 42, receive, started, owner=turn)
            if result["event"] == "cancelled":
                LOG.info("Reply %s/%s cancelled after %s frames", self.language, turn.plan[0], result["frames"])
                return
            turn.done = True
            self.release(turn)
            if not turn.stale:
                self.send("rendered", turn=turn.number, vidu_ms=round(result["seconds"] * 1000), frames=result["frames"],
                          underrun_frames=turn.underrun_frames)
                LOG.info("Reply %s/%s generated %s frames in %.3fs; %s buffered at start, %s held frames; window gaps %s",
                         self.language, turn.plan[0], result["frames"], result["seconds"], turn.frames_at_start,
                         turn.underrun_frames, result.get("window_gaps"))
        except Exception as error:
            if self.current_turn is turn:
                self.playback.held_frame = None
            LOG.exception("Avatar render failed")
            self.send("error", message=str(error))

    def abandon(self, turn):
        """Drop a turn's media and stop its GPU render so the next reply does not queue behind it."""
        turn.stale = True
        turn.frames.clear()
        if turn.reply_task:
            turn.reply_task.cancel()
        self.service.worker.cancel(turn)

    def begin(self):
        if self.current_turn:
            if self.current_turn.accepted and not self.current_turn.done:
                LOG.info("Avatar %s turn %s superseded by recognized speech", self.language, self.current_turn.number)
            self.abandon(self.current_turn)
        self.playback.interrupt()
        self.turn_count += 1
        self.current_turn = Turn(self.turn_count)
        self.send("listening", turn=self.turn_count)

    def acknowledge(self, turn):
        """Play a pre-rendered "let me think" clip so the avatar reacts while an uncached reply renders."""
        if self.playback.busy():
            return
        options = self.service.acknowledgements.get(self.language)
        if not options:
            return
        frames, audio_start = options[self.acknowledgements % len(options)]
        self.acknowledgements += 1
        start, _ = self.playback.append(frames)
        reacted = self.playback.origin + start / FPS + audio_start
        self.send("reacting", turn=turn.number, react_wait_ms=round((reacted - turn.speech_end) * 1000))

    def partial(self, transcript, speaking, quiet_seconds):
        if not transcript:
            return
        turn = self.current_turn
        self.send("partial", transcript=transcript, turn=turn.number)
        if self.dialogue:
            # Start the LLM during the trailing pause; the endpoint reuses it if the final transcript matches.
            if quiet_seconds >= SPECULATE_SILENCE and comparable(transcript) != comparable(turn.speculation):
                if turn.reply_task:
                    turn.reply_task.cancel()
                turn.speculation = transcript
                turn.reply_task = asyncio.create_task(self.compose(transcript))
            return
        plan = reply_plan(transcript, self.language)
        if (speaking and plan is not None and turn.plan is None and plan == turn.candidate
                and (self.language, plan[1]) not in self.service.quick_replies):
            turn.plan = plan
            self.spawn(self.render(turn))
        turn.candidate = plan

    async def compose(self, transcript):
        messages = [{"role": "system", "content": DIALOGUE_PROMPTS[self.language]}, *self.history,
                    {"role": "user", "content": transcript}]
        try:
            return ("chat", await self.dialogue.complete(messages)), None
        except DialogueError as error:
            return reply_plan(transcript, self.language) or ("clarify", FALLBACKS[self.language]), str(error)

    async def answer(self, turn, speculative):
        started = time.monotonic()
        try:
            turn.plan, failure = await turn.reply_task
        except asyncio.CancelledError:
            if turn.stale or self.closed:
                return
            raise
        dialogue_ms = round((time.monotonic() - started) * 1000)
        if self.closed or turn.stale:
            return
        if failure:
            self.send("llm_fallback", turn=turn.number, message=f"{failure} 已使用内置回复。")
        self.send("reply_text", turn=turn.number, reply=turn.plan[1], dialogue_ms=dialogue_ms)
        LOG.info("Avatar %s turn %s dialogue=%s in %sms after endpoint%s", self.language, turn.number, turn.plan[0],
                 dialogue_ms, " (speculative)" if speculative else "")
        await self.render(turn)

    def finish(self, transcript, speech_end, speech_samples):
        turn = self.current_turn
        speech_ms = round(speech_samples * 1000 / ASR_RATE)
        if not transcript.strip():
            self.abandon(turn)
            self.send("unrecognized", turn=turn.number, speech_ms=speech_ms)
            return
        started = time.monotonic()
        final = None if self.dialogue else reply_plan(transcript, self.language) or ("clarify", FALLBACKS[self.language])
        if turn.plan is not None and turn.plan != final:
            self.abandon(turn)
            turn = self.current_turn = Turn(turn.number)
        turn.endpoint = started
        turn.speech_end = speech_end
        turn.transcript = transcript
        turn.accepted = True
        # A reply started before the endpoint is reused when it answers the transcript we ended up with.
        speculative = (turn.reply_task is not None and comparable(turn.speculation) == comparable(transcript)
                       if final is None else turn.plan is not None)
        LOG.info("Avatar %s turn %s confirmed intent=%s", self.language, turn.number, final[0] if final else "chat")
        self.send("endpoint", transcript=transcript, turn=turn.number, speech_end_clock_ms=speech_end * 1000,
                  endpoint_detection_ms=round((turn.endpoint - speech_end) * 1000), speech_ms=speech_ms,
                  reusing_speculation=speculative)
        if final is None or (self.language, final[1]) not in self.service.quick_replies:
            self.acknowledge(turn)
        if final is None:
            if not speculative:
                if turn.reply_task:
                    turn.reply_task.cancel()
                turn.reply_task = asyncio.create_task(self.compose(transcript))
            self.spawn(self.answer(turn, speculative))
            return
        self.send("reply_text", turn=turn.number, reply=final[1], dialogue_ms=round((time.monotonic() - started) * 1000))
        if turn.plan is None:
            turn.plan = final
            self.spawn(self.render(turn))
        else:
            self.release(turn)

    async def microphone(self, packets):
        resampler = av.AudioResampler(format="s16", layout="mono", rate=ASR_RATE)
        preroll = bytearray()
        pcm_buf = bytearray()
        onset = 0
        onset_silence = 0
        heard = 0
        silence = 0
        speech_end = 0
        partial_at = 0
        mic_receiving = False
        turn_started = False
        previous_partial = ""
        async for packet in packets:
            if self.closed:
                break
            for frame in resampler.resample(packet):
                sample = frame.to_ndarray().reshape(-1)
                if not mic_receiving:
                    mic_receiving = True
                    self.send("mic_receiving")
                    LOG.info("Avatar %s microphone connected", self.language)
                raw = sample.tobytes()
                voiced = self.vad(sample) if self.vad else np.sqrt(np.mean(sample.astype(np.float32) ** 2)) > 300
                if voiced:
                    speech_end = time.monotonic()
                if not heard:
                    if voiced:
                        onset += len(sample)
                        onset_silence = 0
                    else:
                        onset_silence += len(sample)
                        if onset_silence >= int(0.08 * ASR_RATE):
                            onset = 0
                    if onset < int(0.08 * ASR_RATE):
                        preroll.extend(raw)
                        del preroll[:-int(0.24 * ASR_RATE * 2)]
                        continue
                    pcm_buf.clear()
                    if preroll:
                        pcm_buf.extend(preroll)
                        preroll.clear()
                    heard = onset - len(sample)
                    partial_at, silence = 0, 0
                    turn_started = False
                    previous_partial = ""
                heard += len(sample)
                silence = 0 if voiced else silence + len(sample)
                pcm_buf.extend(raw)
                if heard - partial_at >= ASR_RATE // 3 and len(pcm_buf) >= int(0.3 * ASR_RATE * 2):
                    partial_at = heard
                    text = await asyncio.to_thread(self.service.asr.transcribe, bytes(pcm_buf), self.language)
                    if text and not turn_started:
                        reply_active = self.playback.tail > self.playback.current() or (
                            self.current_turn is not None and self.current_turn.accepted and not self.current_turn.done)
                        if not reply_active or text == previous_partial:
                            self.begin()
                            turn_started = True
                    if turn_started:
                        self.partial(text, silence < int(0.35 * ASR_RATE), silence / ASR_RATE)
                    previous_partial = text
                if silence >= int(self.endpoint_silence * ASR_RATE) or heard >= 12 * ASR_RATE:
                    text = await asyncio.to_thread(self.service.asr.transcribe, bytes(pcm_buf), self.language)
                    pcm_buf.clear()
                    if text and not turn_started:
                        self.begin()
                        turn_started = True
                    if turn_started:
                        self.finish(text, speech_end, heard - silence)
                    elif self.playback.tail <= self.playback.current() and (
                        self.current_turn is None or not self.current_turn.accepted or self.current_turn.done):
                        self.send("unrecognized", speech_ms=round((heard - silence) * 1000 / ASR_RATE))
                    heard, onset, onset_silence = 0, 0, 0

    async def close(self):
        if self.closed:
            return
        self.closed = True
        if self.current_turn:
            self.abandon(self.current_turn)
        if self.peer is not None:
            await self.peer.close()
        if self.socket is not None:
            await self.socket.close()
        if self.service.session is self:
            self.service.session = None


class Service:
    def __init__(self, config):
        self.config = config
        self.worker = NativeWorker(config)
        self.asr = None
        self.intro = {}
        self.tts = None
        self.voice = None
        self.quick_replies = {}
        self.acknowledgements = {}
        self.idle = []
        self.vad = None
        self.session = None
        self.turn_lock = asyncio.Lock()
        self.dialogue_tests = asyncio.Semaphore(2)
        self.phase = "loading"
        self.error = None
        # Portrait currently loaded in the worker. `source` is the upload as received, kept so
        # that changing only the size refits the original rather than the previous fit's output.
        self.portrait = config.work / "portrait.png"
        self.portrait_source = config.work / "portrait-source"
        self.voices_dir = config.work / "voices"
        self.staged_clones = {}
        self.size_key = getattr(config, "size", None) or portraits.DEFAULT_SIZE
        self.fit = "pad"
        self.engine_type = getattr(config, "engine_type", "h3")
        self.avatar_size = (0, 0)
        self.reconfiguring = asyncio.Lock()
        self.warmup_task = None
        self.pregen_task = None
        self.pregen_owner = object()
        self.pregen_stopping = False
        self.default_dialogue = self.load_dialogue()
        if self.default_dialogue:
            LOG.info("Dialogue endpoint from %s: %s", config.env, self.default_dialogue.url)

    def h3_available(self):
        h3_bin = getattr(self.config, "h3_engine", None)
        h3_models = getattr(self.config, "h3_models", None)
        return bool(h3_bin and h3_bin.is_file() and h3_models and h3_models.is_dir())

    def s3_available(self):
        s3_bin = getattr(self.config, "s3_engine", None)
        return bool(s3_bin and s3_bin.is_file() and (self.config.models / "diffusion_models").is_dir())

    def flashhead_available(self):
        fh_models = getattr(self.config, "flashhead_models", None)
        fh_worker = Path(__file__).resolve().parents[3] / "engines/nvidia/flashhead/scripts/flashhead_live_worker.py"
        return bool(
            fh_worker.is_file()
            and fh_models
            and (fh_models / "Model_Lite").is_dir()
            and (fh_models / "VAE_LTX").is_dir()
        )

    def video_engine_catalog(self):
        items = []
        if self.h3_available():
            items.append({"key": "h3", "name": "SenseNova-Realita (H3)"})
        if self.s3_available():
            items.append({"key": "vidu-s3", "name": "Vidu S3"})
        if self.flashhead_available():
            items.append({"key": "flashhead", "name": "SoulX-FlashHead Lite (1.3B)"})
        if not items:
            items.append({"key": self.engine_type, "name": self.engine_type})
        return items

    def voice_catalog(self):
        return self.tts.voices() if self.tts else []

    def speech_file(self, text, target):
        """Synthesize with MOSS and write the driving track, padded to a half-second duration.

        MOSS emits 48 kHz stereo float32 planar, which is already the track's format, so the
        only conversion here is the scale to signed 16-bit and the interleave.
        """
        wave_form = self.tts.synthesize(text, self.voice)
        duration = min(12, max(1, math.ceil((wave_form.shape[1] / tts.SAMPLE_RATE + 0.20) * 2) / 2))
        voice = (np.clip(wave_form.T, -1, 1) * 32767).astype("<i2").reshape(-1)
        samples = np.zeros(round(duration * RATE) * 2, dtype="<i2")
        samples[:len(voice)] = voice[:len(samples)]
        with wave.open(str(target), "wb") as output:
            output.setnchannels(2)
            output.setsampwidth(2)
            output.setframerate(RATE)
            output.writeframes(samples.tobytes())
        audible = np.flatnonzero(np.abs(samples.astype(np.int32)) > 256)
        audio_start = (int(audible[0]) // 2 / RATE if audible.size else 0) + NATIVE_AUDIO_LEAD_FRAMES / FPS
        return duration, audio_start

    async def render_speech(self, language, text, seed, receive, started=None, owner=None):
        with tempfile.TemporaryDirectory(dir=self.config.work, prefix="speech-") as directory:
            speech_started = time.monotonic()
            target = Path(directory) / "drive.wav"
            duration, audio_start = await asyncio.to_thread(self.speech_file, text, target)
            tts_ms = round((time.monotonic() - speech_started) * 1000)
            on_started = (lambda frames: started(frames, audio_start, tts_ms)) if started else None
            return await self.worker.generate(duration=duration, audio=target, seed=seed, receive=receive,
                                              started=on_started, owner=owner)

    async def prerender(self, language, text, owner=None):
        frames, onset = [], []
        result = await self.render_speech(language, text, 42, frames.extend,
                                          lambda _frames, audio_start, _tts_ms: onset.append(audio_start), owner=owner)
        if result.get("event") == "cancelled" or not onset:
            return None
        return frames, onset[0]

    def load_vad(self):
        path = self.config.vad
        if not path.is_file():
            LOG.warning("%s not found; using the energy threshold for speech detection", path)
            return None
        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = options.intra_op_num_threads = 1
        options.log_severity_level = 3
        return onnxruntime.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])

    def fit_portrait(self, data=None):
        """Fit the current source portrait to the chosen size, writing the worker's input image.

        With no upload yet, the bundled demo portrait is the source. Returns the avatar size,
        which is the generated size before any upscale.
        """
        if data is not None:
            self.portrait_source.write_bytes(data)
        source = self.portrait_source if self.portrait_source.is_file() else self.config.image
        spec = portraits.SIZES[self.size_key]
        png, width, height = portraits.fit_portrait(source.read_bytes(), spec["short"], self.fit)
        self.portrait.write_bytes(png)
        return width, height

    async def warmup(self):
        try:
            self.avatar_size = await asyncio.to_thread(self.fit_portrait)
            scale = portraits.SIZES[self.size_key]["scale"]
            await self.worker.start(self.portrait, *self.avatar_size, scale, engine_type=self.engine_type)
            self.vad = await asyncio.to_thread(self.load_vad)
            self.phase = "generating_idle"
            if self.engine_type in ("h3", "flashhead"):
                # Single calm 5s silent clip wrapped via seamless ping-pong (~10s cycle):
                # eliminates multi-seed repaint/flash AND speeds up startup ~2x.
                idle_clip = []
                measured = await self.worker.generate(duration=5, seed=IDLE_SEEDS[0], receive=idle_clip.extend)
                LOG.info("Generated %s seamless ping-pong idle (%d frames -> %d loop) in %.3fs",
                         self.engine_type, len(idle_clip), max(len(idle_clip), 2 * len(idle_clip) - 2), measured["seconds"])
                self.idle = pingpong_loop(idle_clip)
            else:
                clips = []
                for seed in IDLE_SEEDS:
                    clips.append([])
                    measured = await self.worker.generate(duration=IDLE_SECONDS, seed=seed, receive=clips[-1].extend)
                    LOG.info("Generated silent motion %s in %.3fs", seed, measured["seconds"])
                self.idle = crossfade_loop(clips)
            if self.tts is None:
                self.tts = await asyncio.to_thread(tts.MossTts, self.config.moss)
                await asyncio.to_thread(self.load_custom_voices)
                self.voice = self.voice if self.voice in self.tts.offered else self.tts.default_voice
            if self.asr is None:
                self.asr = await asyncio.to_thread(asr_engine.SenseVoiceAsr, self.config.asr)
                LOG.info("SenseVoice ASR ready from %s", self.config.asr)
            for language in self.config.language:
                if self.pregen_stopping:
                    return
                introduction = LANGUAGES[language]
                self.phase = "generating_intro"
                self.intro[language] = []
                elapsed = await self.render_speech(language, introduction, 42, self.intro[language].extend,
                                                   owner=self.pregen_owner)
                if self.pregen_stopping or elapsed.get("event") == "cancelled":
                    return
                LOG.info("Generated %s introduction in %.3fs", language, elapsed["seconds"])
            LOG.info("Window gap profile %s", [round(gap, 3) for gap in self.worker.gap_profile(0, 6)])
            self.phase = "ready"
            self.pregen_task = asyncio.create_task(self.pregenerate_replies())
        except Exception as error:
            self.phase, self.error = "error", str(error)
            LOG.exception("Avatar warmup failed")

    async def rewarm_voice(self):
        """Regenerate only the voice-dependent intros (and background replies) without restarting the worker."""
        try:
            if self.asr is None:
                self.asr = await asyncio.to_thread(asr_engine.SenseVoiceAsr, self.config.asr)
            for language in self.config.language:
                if self.pregen_stopping:
                    return
                introduction = LANGUAGES[language]
                self.phase = "generating_intro"
                self.intro[language] = []
                elapsed = await self.render_speech(language, introduction, 42, self.intro[language].extend,
                                                   owner=self.pregen_owner)
                if self.pregen_stopping or elapsed.get("event") == "cancelled":
                    return
                LOG.info("Generated %s introduction in %.3fs", language, elapsed["seconds"])
            self.phase = "ready"
            self.pregen_task = asyncio.create_task(self.pregenerate_replies())
        except Exception as error:
            self.phase, self.error = "error", str(error)
            LOG.exception("Voice rewarm failed")

    async def pregenerate_replies(self):
        """Warm acknowledgements and quick replies in the background once the demo is ready.

        Waiting for `self.session is None` and taking `self.turn_lock` per clip keeps a live
        conversation from ever queuing behind background pre-generation.
        """
        try:
            for language in self.config.language:
                for text in ACKNOWLEDGEMENTS[language]:
                    if self.pregen_stopping:
                        return
                    while self.session is not None:
                        if self.pregen_stopping:
                            return
                        await asyncio.sleep(0.5)
                    async with self.turn_lock:
                        clip = await self.prerender(language, text, owner=self.pregen_owner)
                    if clip is None or self.pregen_stopping:
                        return
                    self.acknowledgements.setdefault(language, []).append(clip)
                for replies in QUICK_REPLIES:
                    if self.pregen_stopping:
                        return
                    text = replies[language]
                    while self.session is not None:
                        if self.pregen_stopping:
                            return
                        await asyncio.sleep(0.5)
                    async with self.turn_lock:
                        clip = await self.prerender(language, text, owner=self.pregen_owner)
                    if clip is None or self.pregen_stopping:
                        return
                    self.quick_replies[language, text] = clip
            LOG.info("Background quick-reply pre-generation complete")
        except asyncio.CancelledError:
            raise
        except Exception:
            LOG.exception("Background quick-reply pre-generation failed")

    async def reconfigure(self, data, size_key, fit, engine_type=None):
        """Swap the portrait, avatar size, or video generation engine and warm up again.

        Everything prerendered — the idle loop, the introductions, the quick replies and the
        acknowledgements — is frames at the old geometry/engine, so all of it is dropped before the
        worker restarts. An active conversation is closed first: its tracks are already
        publishing the old size.
        """
        async with self.reconfiguring:
            if self.session is not None:
                await self.session.close()
            self.pregen_stopping = True
            self.worker.cancel(self.pregen_owner)
            for task in (self.warmup_task, self.pregen_task):
                if task is not None:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
            self.warmup_task = self.pregen_task = None
            self.pregen_stopping = False
            await self.worker.close()
            self.size_key, self.fit = size_key, fit
            if engine_type is not None:
                self.engine_type = engine_type
            if data is not None:
                await asyncio.to_thread(self.portrait_source.write_bytes, data)
            self.idle = []
            self.intro.clear()
            self.quick_replies.clear()
            self.acknowledgements.clear()
            self.phase, self.error = "loading", None
            self.worker = NativeWorker(self.config)
            self.warmup_task = asyncio.create_task(self.warmup())

    async def set_engine(self, request):
        """Switch the active avatar video generation engine between H3 (SenseNova-Realita) and Vidu S3."""
        self.check_origin(request)
        payload = await request.json()
        target = str(payload.get("engine", "")).strip()
        available = {item["key"] for item in self.video_engine_catalog()}
        if target not in available:
            raise web.HTTPBadRequest(text=f"Unsupported or unavailable video engine: {target}")
        if target == self.engine_type and self.phase != "error":
            return web.json_response({"video_engine": self.engine_type, "phase": self.phase})
        LOG.info("Switching avatar video engine: %s -> %s", self.engine_type, target)
        await self.reconfigure(None, self.size_key, self.fit, engine_type=target)
        return web.json_response({"video_engine": self.engine_type, "phase": self.phase})

    async def set_portrait(self, request):
        """Accept a portrait upload and/or a size change, then rebuild the worker."""
        self.check_origin(request)
        size_key, fit, data = self.size_key, self.fit, None
        reader = await request.multipart()
        while (part := await reader.next()) is not None:
            if part.name == "size":
                size_key = (await part.text()).strip()
            elif part.name == "fit":
                fit = (await part.text()).strip()
            elif part.name == "portrait":
                data = await part.read(decode=False)
        if size_key not in portraits.SIZES:
            raise web.HTTPBadRequest(text=f"Unknown size {size_key}")
        if fit not in portraits.FIT_MODES:
            raise web.HTTPBadRequest(text=f"Unknown fit {fit}")
        if data is not None:
            if not data:
                raise web.HTTPBadRequest(text="Portrait upload is empty")
            # Fit it once here so a bad upload is reported to the page instead of
            # failing later inside warmup, where the only signal is the error phase.
            try:
                await asyncio.to_thread(portraits.fit_portrait, data, portraits.SIZES[size_key]["short"], fit)
            except Exception as error:
                raise web.HTTPBadRequest(text=f"Portrait could not be used: {error}") from error
        await self.reconfigure(data, size_key, fit)
        return web.json_response({"size": size_key, "fit": fit, "phase": self.phase})

    def load_custom_voices(self):
        if self.tts is None or not self.voices_dir.is_dir():
            return
        for path in sorted(self.voices_dir.glob("*.json")):
            try:
                entry = json.loads(path.read_text(encoding="utf-8"))
                self.tts.register_voice(entry["key"], entry["name"], entry["codes"], group=entry.get("group", "custom"))
            except Exception as error:
                LOG.warning("Skipping custom voice %s: %s", path.name, error)

    async def _apply_voice(self, voice):
        """Switch to a registered voice, keeping the video worker alive when already warm."""
        if voice == self.voice:
            return
        if not self.idle:
            self.voice = voice
            await self.reconfigure(None, self.size_key, self.fit)
            return
        async with self.reconfiguring:
            if self.session is not None:
                await self.session.close()
            self.pregen_stopping = True
            self.worker.cancel(self.pregen_owner)
            for task in (self.warmup_task, self.pregen_task):
                if task is not None:
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
            self.warmup_task = self.pregen_task = None
            self.pregen_stopping = False
            self.voice = voice
            self.intro.clear()
            self.quick_replies.clear()
            self.acknowledgements.clear()
            self.phase, self.error = "generating_intro", None
            self.warmup_task = asyncio.create_task(self.rewarm_voice())

    async def set_voice(self, request):
        """Pick the TTS voice. Only the prerendered speech clips depend on the voice, so when the
        worker and idle loop are already warm we keep them alive and only re-render intros."""
        self.check_origin(request)
        payload = await request.json()
        voice = str(payload.get("voice", "")).strip()
        if self.tts is None:
            raise web.HTTPConflict(text="Speech is still loading")
        if voice not in self.tts.offered:
            raise web.HTTPBadRequest(text=f"Unknown voice {voice}")
        await self._apply_voice(voice)
        return web.json_response({"voice": voice, "phase": self.phase})

    async def _persist_and_activate_voice(self, name, codes):
        key = f"custom-{uuid.uuid4().hex[:8]}"
        await asyncio.to_thread(self.tts.register_voice, key, name, codes, "custom")
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        payload = {"key": key, "name": name, "group": "custom", "codes": codes.tolist()}
        await asyncio.to_thread((self.voices_dir / f"{key}.json").write_text, json.dumps(payload), "utf-8")
        await self._apply_voice(key)
        return key

    async def clone_voice(self, request):
        """Encode an uploaded reference audio clip into MOSS RVQ codes (staged or activated)."""
        self.check_origin(request)
        if self.tts is None:
            raise web.HTTPConflict(text="Speech is still loading")
        if self.tts.codec_encoder is None:
            raise web.HTTPServiceUnavailable(text="Voice cloning encoder is not available in this model bundle")
        name, filename, preview_only, data = "", "", False, None
        reader = await request.multipart()
        while (part := await reader.next()) is not None:
            if part.name == "name":
                name = (await part.text()).strip()
            elif part.name == "preview_only":
                preview_only = (await part.text()).strip().lower() in ("1", "true", "yes")
            elif part.name == "audio":
                filename = part.filename or ""
                data = await part.read(decode=False)
        if not name:
            name = Path(filename).stem.strip() if filename else ""
        name = (name or "My Voice")[:40]
        try:
            waveform = await asyncio.to_thread(tts.decode_audio_bytes, data, MAX_CLONE_AUDIO_BYTES)
            codes = await asyncio.to_thread(self.tts.encode_waveform, waveform)
        except ValueError as error:
            raise web.HTTPBadRequest(text=str(error)) from error
        duration_s = round(waveform.shape[1] / tts.SAMPLE_RATE, 2)
        if preview_only:
            clone_id = uuid.uuid4().hex[:12]
            while len(self.staged_clones) >= 8:
                self.staged_clones.pop(next(iter(self.staged_clones)))
            self.staged_clones[clone_id] = codes
            return web.json_response({"clone_id": clone_id, "frames": len(codes), "duration_s": duration_s})
        key = await self._persist_and_activate_voice(name, codes)
        return web.json_response({"voice": key, "voices": self.voice_catalog(), "phase": self.phase,
                                  "frames": len(codes), "duration_s": duration_s})

    async def preview_clone_voice(self, request):
        """Synthesize a short WAV preview for a staged cloned voice."""
        self.check_origin(request)
        if self.tts is None:
            raise web.HTTPConflict(text="Speech is still loading")
        payload = await request.json()
        clone_id = str(payload.get("clone_id", "")).strip()
        text = str(payload.get("text", "")).strip()[:200]
        codes = self.staged_clones.get(clone_id)
        if codes is None:
            raise web.HTTPNotFound(text="Cloned voice draft expired; please upload or record again")
        if not text:
            raise web.HTTPBadRequest(text="Preview text is empty")
        waveform = await asyncio.to_thread(self.tts.synthesize_with_codes, text, codes)
        pcm = (np.clip(waveform.T, -1, 1) * 32767).astype("<i2").reshape(-1)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setnchannels(tts.CHANNELS)
            wav.setsampwidth(2)
            wav.setframerate(tts.SAMPLE_RATE)
            wav.writeframes(pcm.tobytes())
        return web.Response(body=buf.getvalue(), content_type="audio/wav", headers={"Cache-Control": "no-store"})

    async def save_clone_voice(self, request):
        """Name, persist, and activate a staged cloned voice."""
        self.check_origin(request)
        if self.tts is None:
            raise web.HTTPConflict(text="Speech is still loading")
        payload = await request.json()
        clone_id = str(payload.get("clone_id", "")).strip()
        name = str(payload.get("name", "")).strip()[:40] or "My Voice"
        codes = self.staged_clones.pop(clone_id, None)
        if codes is None:
            raise web.HTTPNotFound(text="Cloned voice draft expired; please upload or record again")
        key = await self._persist_and_activate_voice(name, codes)
        return web.json_response({"voice": key, "voices": self.voice_catalog(), "phase": self.phase})

    async def status(self, _request):
        return web.json_response({"phase": self.phase, "error": self.error, "languages": self.config.language,
                                  "busy": self.session is not None, "proxy_origins": self.config.allowed_origin,
                                  "configured_dialogue": self.default_dialogue is not None,
                                  "sizes": [{"key": key, "short": spec["short"], "scale": spec["scale"]}
                                            for key, spec in portraits.SIZES.items()],
                                  "size": self.size_key, "fit": self.fit,
                                  "avatar_width": self.avatar_size[0], "avatar_height": self.avatar_size[1],
                                  "output_width": GEOMETRY.width, "output_height": GEOMETRY.height,
                                  "voices": self.voice_catalog(), "voice": self.voice,
                                  "video_engines": self.video_engine_catalog(), "video_engine": self.engine_type,
                                  "server_clock_ms": time.monotonic() * 1000}, headers={"Cache-Control": "no-store"})

    def check_origin(self, request):
        origin = request.headers.get("Origin")
        if origin and origin != f"{request.scheme}://{request.host}" and origin not in self.config.allowed_origin:
            LOG.warning("Rejected origin %s: expected %s://%s, or name it with --allowed-origin",
                        origin, request.scheme, request.host)
            raise web.HTTPForbidden(text="Avatar origin is not allowed")

    def parse_dialogue(self, payload):
        return DialogueConfig.parse(payload, self.config.allowed_llm_origin)

    def load_dialogue(self):
        """Dialogue configured in .env, used for conversations whose page left the LLM form empty."""
        settings = load_env(self.config.env)
        payload = {name: settings.get(f"LOCAVATAR_LLM_{name.upper()}", "") for name in ("endpoint", "model", "api_key")}
        if not any(value.strip() for value in payload.values()):
            return None
        try:
            # The operator chose this endpoint, so it is trusted even on plain HTTP or a private address.
            origin = URL(payload["endpoint"].strip()).origin()
            return DialogueConfig.parse(payload, [*self.config.allowed_llm_origin, origin])
        except (DialogueError, ValueError) as error:
            LOG.warning("Ignoring the LLM settings in %s: %s", self.config.env, error)
            return None

    async def test_dialogue(self, request):
        self.check_origin(request)
        if self.dialogue_tests.locked():
            return web.json_response({"error": "接口测试繁忙，请稍后重试。"}, status=429)
        try:
            dialogue = self.parse_dialogue(await request.json())
            if dialogue is None:
                raise DialogueError("请填写接口地址和模型 ID。")
            async with self.dialogue_tests:
                started = time.monotonic()
                reply = await dialogue.complete([{"role": "user", "content": "Reply with a short greeting."}])
                return web.json_response({"reply": reply, "milliseconds": round((time.monotonic() - started) * 1000)},
                                         headers={"Cache-Control": "no-store"})
        except DialogueError as error:
            return web.json_response({"error": str(error)}, status=400)
        except ValueError:
            return web.json_response({"error": "无效的 LLM 配置。"}, status=400)

    def connect(self, language, *, socket=None, dialogue=None):
        if self.phase != "ready":
            raise web.HTTPServiceUnavailable(text="Avatar is warming up")
        if language not in self.intro:
            raise web.HTTPBadRequest(text="Expected an enabled avatar language")
        if self.session is not None:
            raise web.HTTPConflict(text="The local GPU already has an active avatar session")
        self.session = Session(self, language, socket=socket, dialogue=dialogue or self.default_dialogue)
        return self.session

    async def stream(self, request):
        self.check_origin(request)
        sample_rate = request.query.get("rate", "")
        if not re.fullmatch(r"[0-9]{5}", sample_rate) or not 16000 <= int(sample_rate) <= 96000:
            raise web.HTTPBadRequest(text="Expected a supported microphone sample rate")
        sample_rate = int(sample_rate)
        socket = web.WebSocketResponse(heartbeat=15, max_msg_size=16384)
        session = self.connect(request.query.get("language"), socket=socket)

        async def microphone():
            initial = True
            async for message in socket:
                if initial and message.type == web.WSMsgType.TEXT:
                    initial = False
                    try:
                        session.dialogue = self.parse_dialogue(json.loads(message.data)) or self.default_dialogue
                    except DialogueError as error:
                        session.send("llm_fallback", message=f"{error} 已使用内置回复。")
                    except ValueError:
                        session.send("llm_fallback", message="LLM 配置无效，已使用内置回复。")
                    continue
                if message.type == web.WSMsgType.BINARY and len(message.data) == sample_rate // 50 * 2:
                    initial = False
                    audio = av.AudioFrame(format="s16", layout="mono", samples=len(message.data) // 2)
                    audio.sample_rate = sample_rate
                    audio.planes[0].update(message.data)
                    yield audio

        async def media():
            muxer = LiveMp4()
            try:
                await asyncio.wait_for(socket.send_bytes(muxer.drain()), 3)
                session.introduce()
                index = 0
                while not socket.closed:
                    await session.playback.pace(index / FPS)
                    if socket.closed:
                        break
                    rgb, pcm = session.playback.frame(index)
                    data = await asyncio.to_thread(muxer.encode, index, rgb, pcm)
                    while session.events:
                        await asyncio.wait_for(socket.send_str(session.events.popleft()), 3)
                    if data:
                        await asyncio.wait_for(socket.send_bytes(data), 3)
                    index += 1
            finally:
                muxer.container.close()

        try:
            await socket.prepare(request)
            tasks = (asyncio.create_task(session.microphone(microphone())), asyncio.create_task(media()))
            try:
                finished, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in finished:
                    task.result()
            finally:
                await socket.close(drain=False)
                await asyncio.gather(*tasks, return_exceptions=True)
        except (ConnectionError, asyncio.TimeoutError):
            pass
        finally:
            await session.close()
        return socket

    async def offer(self, request):
        self.check_origin(request)
        if self.phase != "ready":
            raise web.HTTPServiceUnavailable(text="Avatar is warming up")
        payload = await request.json()
        language = payload.get("language")
        if payload.get("type") != "offer" or not isinstance(payload.get("sdp"), str):
            raise web.HTTPBadRequest(text="Expected an audio/video WebRTC offer and an enabled language")
        try:
            dialogue = self.parse_dialogue(payload.get("llm"))
        except DialogueError as error:
            raise web.HTTPBadRequest(text=str(error)) from error
        session = self.connect(language, dialogue=dialogue)
        peer = session.peer

        @peer.on("connectionstatechange")
        async def connection_changed():
            if peer.connectionState in ("failed", "closed"):
                await session.close()

        @peer.on("datachannel")
        def channel_open(channel):
            if session.channel is not None or channel.label != "avatar":
                channel.close()
                return
            session.channel = channel
            session.introduce()

            @channel.on("message")
            def channel_message(message):
                if message == "close":
                    asyncio.create_task(session.close())

            @channel.on("close")
            def channel_closed():
                asyncio.create_task(session.close())

        @peer.on("track")
        def track_received(track):
            if track.kind == "audio" and not session.recording:
                session.recording = True
                session.spawn(session.microphone(track_frames(track)))

        try:
            await peer.setRemoteDescription(RTCSessionDescription(sdp=payload["sdp"], type="offer"))
            peer.addTrack(LiveVideo(session.playback))
            peer.addTrack(LiveAudio(session.playback))
            await peer.setLocalDescription(await peer.createAnswer())
        except Exception:
            await session.close()
            raise

        async def expire():
            await asyncio.sleep(20)
            if peer.connectionState != "connected":
                await session.close()

        session.spawn(expire())
        return web.json_response({"sdp": peer.localDescription.sdp, "type": peer.localDescription.type})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=lambda value: Path(value).resolve(), default=None,
                        help="Path to native engine binary (vidu_generate or h3_stream_daemon; optional for flashhead)")
    for argument in ("models", "image", "work"):
        parser.add_argument(f"--{argument}", type=lambda value: Path(value).resolve(), required=True)
    for argument in ("moss", "asr", "vad"):
        parser.add_argument(f"--{argument}", type=lambda value: Path(value).resolve(), default=None)
    parser.add_argument("--engine-type", choices=("vidu-s3", "h3", "flashhead"), default="h3",
                        help="Initial avatar video engine backend: h3 (SenseNova-Realita), vidu-s3, or flashhead (SoulX-FlashHead Lite)")
    parser.add_argument("--s3-engine", type=lambda value: Path(value).resolve(), default=None,
                        help="Path to vidu_generate binary (auto-detected beside --engine if omitted)")
    parser.add_argument("--h3-engine", type=lambda value: Path(value).resolve(), default=None,
                        help="Path to h3_stream_daemon binary (auto-detected beside --engine if omitted)")
    _repo_root = Path(__file__).resolve().parents[3]
    _default_h3_models = next(
        (
            p for p in (
                _repo_root / "models" / "h3-realtime",
                _repo_root / "models" / "SenseNova-Realita-V1.0-Comfyui",
                _repo_root.parent / "models" / "h3-realtime",
                _repo_root.parent / "models" / "SenseNova-Realita-V1.0-Comfyui",
            )
            if p.is_dir()
        ),
        _repo_root / "models" / "h3-realtime",
    )
    _default_flashhead_models = next(
        (
            p for p in (
                _repo_root / "models" / "SoulX-FlashHead-1_3B-Lite",
                _repo_root / "models" / "SoulX-FlashHead-1_3B",
                _repo_root.parent / "models" / "SoulX-FlashHead-1_3B-Lite",
                _repo_root.parent / "models" / "SoulX-FlashHead-1_3B",
            )
            if (p / "Model_Lite").is_dir() and (p / "VAE_LTX").is_dir()
        ),
        _repo_root / "models" / "SoulX-FlashHead-1_3B-Lite",
    )
    parser.add_argument("--h3-models", type=lambda value: Path(value).resolve(),
                        default=_default_h3_models,
                        help="H3 Realtime (SenseNova-Realita-V1.0) model root when --engine-type h3")
    parser.add_argument("--flashhead-models", type=lambda value: Path(value).resolve(),
                        default=_default_flashhead_models,
                        help="SoulX-FlashHead-1_3B Lite model root (Model_Lite/ + VAE_LTX/) when --engine-type flashhead")
    parser.add_argument("--wav2vec-dir", type=lambda value: Path(value).resolve(), default=None,
                        help="Optional wav2vec2-base-960h directory for SoulX-FlashHead (auto-reuses Vidu S3 wav2vec2 if omitted)")
    parser.add_argument("--flashhead-fp8", action="store_true",
                        help="Enable FP8 W8A8 GEMM for SoulX-FlashHead Lite DiT")
    parser.add_argument("--flashhead-no-compile", action="store_true",
                        help="Disable torch.compile for SoulX-FlashHead Lite")
    parser.add_argument("--h3-variant", default="nvfp4-base",
                        help="H3 DiT variant (nvfp4-base [default: 4-step Renoise + FAST8], nvfp4-dwd [2-step], int8)")
    parser.add_argument("--h3-lora", default=None,
                        help="Optional H3 LoRA preset or filename under loras/ when --engine-type h3")
    parser.add_argument("--h3-attention", default="sage-int8", choices=("sage-int8", "flash-bf16"),
                        help="H3 attention backend (default: sage-int8)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8894)
    parser.add_argument("--allowed-origin", action="append", default=[], help="Allow an external page origin served through a reverse proxy. Repeat for additional origins.")
    parser.add_argument("--language", nargs="+", choices=LANGUAGES, default=["zh", "en"])
    parser.add_argument("--size", choices=list(portraits.SIZES), default=None,
                        help="Initial avatar size preset (defaults to 480x2 on >=28 GiB Blackwell, 288x2 otherwise)")
    parser.add_argument("--weight-cache", type=lambda value: Path(value).resolve(), default=None,
                        help="Directory on fast local storage for preprocessed Backbone/Refiner safetensors cache")
    parser.add_argument("--allowed-llm-origin", action="append", type=lambda value: URL(value).origin(), default=[],
                        help="Allow a trusted private HTTP(S) origin for Chat Completions")
    parser.add_argument("--dist", type=Path, default=Path(__file__).resolve().parents[1] / "dist")
    parser.add_argument("--env", type=Path, default=Path(__file__).resolve().parents[3] / ".env",
                        help="Optional file holding LOCAVATAR_LLM_* settings. See .env.example.")
    config = parser.parse_args()
    # Auto-discover sibling vidu_generate and h3_stream_daemon binaries so engines can be switched live.
    if config.s3_engine is None and config.engine is not None:
        cand_s3 = config.engine if config.engine.name == "vidu_generate" else config.engine.with_name("vidu_generate")
        config.s3_engine = cand_s3 if cand_s3.is_file() else None
    if config.h3_engine is None and config.engine is not None:
        cand_h3 = config.engine if config.engine.name == "h3_stream_daemon" else config.engine.with_name("h3_stream_daemon")
        config.h3_engine = cand_h3 if cand_h3.is_file() else None
    if config.engine_type == "h3" and not (config.h3_engine and config.h3_engine.is_file() and config.h3_models.is_dir()):
        if config.s3_engine and config.s3_engine.is_file():
            LOG.warning("H3 engine/models unavailable; falling back to vidu-s3")
            config.engine_type = "vidu-s3"
        elif (config.flashhead_models / "Model_Lite").is_dir() and (config.flashhead_models / "VAE_LTX").is_dir():
            LOG.warning("H3/S3 unavailable; falling back to flashhead")
            config.engine_type = "flashhead"
    if config.moss is None:
        config.moss = config.models / "tts" / "moss-tts-nano-onnx"
    if config.asr is None:
        config.asr = config.models / "asr" / "sensevoice-small-int8"
    if config.vad is None:
        config.vad = config.models / "vad" / "silero_vad.onnx"
    config.work.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    profile = detect_gpu_profile(config.s3_engine or config.engine) if (config.s3_engine or config.engine) else {
        "compute": "flashhead", "vram_gib": 0.0, "mxfp8_supported": False, "flags": [], "default_size": "512",
    }
    config.engine_flags = profile["flags"]
    if config.size is None:
        config.size = "512" if config.engine_type == "flashhead" else profile["default_size"]
    fh_ok = (config.flashhead_models / "Model_Lite").is_dir() and (config.flashhead_models / "VAE_LTX").is_dir()
    LOG.info(
        "GPU profile: %s (%.1f GiB VRAM, mxfp8=%s) -> active engine=%s (s3=%s, h3=%s, flashhead=%s), initial size %s",
        profile["compute"], profile["vram_gib"], profile["mxfp8_supported"],
        config.engine_type, bool(config.s3_engine), bool(config.h3_engine and config.h3_models.is_dir()), fh_ok,
        config.size,
    )
    service = Service(config)
    # 96 KiB covers an SDP offer and the LLM form; a portrait upload is the only large body,
    # and 24 MiB is well past any camera JPEG while still refusing a file meant to exhaust memory.
    app = web.Application(client_max_size=24 * 1024 * 1024)

    async def lifetime(_app):
        service.warmup_task = asyncio.create_task(service.warmup())
        yield
        for task in (service.warmup_task, service.pregen_task):
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        if service.session:
            await service.session.close()
        await service.worker.close()

    async def index(_request):
        return web.FileResponse(config.dist / "index.html")

    async def poster(_request):
        """The fitted portrait, which is what the worker was started from — the raw upload
        would be the wrong aspect ratio for the page's preview."""
        return web.FileResponse(service.portrait if service.portrait.is_file() else config.image)

    async def shutdown(_app):
        if service.session:
            await service.session.close()

    app.cleanup_ctx.append(lifetime)
    app.on_shutdown.append(shutdown)
    app.router.add_get("/api/avatar-live/status", service.status)
    app.router.add_post("/api/avatar-live/llm/test", service.test_dialogue)
    app.router.add_get("/api/avatar-live/poster", poster)
    app.router.add_post("/api/avatar-live/portrait", service.set_portrait)
    app.router.add_post("/api/avatar-live/engine", service.set_engine)
    app.router.add_post("/api/avatar-live/voice", service.set_voice)
    app.router.add_post("/api/avatar-live/voice/clone", service.clone_voice)
    app.router.add_post("/api/avatar-live/voice/preview", service.preview_clone_voice)
    app.router.add_post("/api/avatar-live/voice/save", service.save_clone_voice)
    app.router.add_post("/api/avatar-live/offer", service.offer)
    app.router.add_get("/api/avatar-live/stream", service.stream)
    app.router.add_get("/", index)
    app.router.add_get("/avatar-live.html", index)
    app.router.add_static("/assets", config.dist / "assets")
    bench_dir = os.environ.get("LOCAVATAR_BENCHMARK_DIR", "").strip()
    if bench_dir and Path(bench_dir).is_dir():
        app.router.add_static("/benchmark", Path(bench_dir).resolve(), show_index=True)
    web.run_app(app, host=config.host, port=config.port, access_log_format='%a %t "%r" %s %b')


if __name__ == "__main__":
    main()
