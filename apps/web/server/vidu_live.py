"""Local WebRTC bridge for the native Vidu Avatar live worker."""

import argparse
import asyncio
import contextlib
import datetime
import json
import logging
import math
import os
import re
import subprocess
import tempfile
import time
import wave
from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from aiohttp import web
from aiortc import AudioStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from aiortc.mediastreams import MediaStreamError
from piper_tts import PiperVoice
from vosk import KaldiRecognizer, Model, SetLogLevel
from yarl import URL

from vidu_live_llm import DialogueConfig, DialogueError

FPS = 24
RATE = 48000
SAMPLES = RATE // FPS
WINDOW_FRAMES = FPS // 2
START_LEAD_FRAMES = 4
NATIVE_AUDIO_LEAD_FRAMES = 1
ASR_RATE = 16000
WIDTH, HEIGHT = 576, 960
SILENT = bytes(SAMPLES * 4)
LOG = logging.getLogger("vidu-live")
LANGUAGES = {
    "zh": ("vosk-model-small-cn-0.22", "zh_CN-huayan-medium.onnx", "你好，我是洛洛。今天想聊点什么？"),
    "en": ("vosk-model-small-en-us-0.15", "en_US-lessac-medium.onnx", "Hi, I'm Lola. What would you like to talk about?"),
}
DIALOGUE_PROMPTS = {
    "zh": "你叫洛洛，是正在和用户语音聊天的数字人。直接回应对方的意思，语气自然随和。"
          "参考前面的聊天，容忍语音识别的口误或重复。用一句自然的中文回答，尽量不超过二十个字。"
          "不要复述用户的话，不要写旁白、Markdown、表情或动作。不要声称做了外部操作。",
    "en": "You are Lola, an avatar chatting aloud with the user. Answer directly in casual, natural spoken English. "
          "Use context and tolerate speech recognition mistakes. Answer in one short sentence, no echoing, "
          "stage directions, Markdown, emojis, or claims of external actions.",
}
FALLBACKS = {"zh": "你能多说一点吗？", "en": "Could you tell me a little more?"}
CAPABILITIES = {
    "zh": "我可以陪你聊天，也能帮你想点子。",
    "en": "I can chat, brainstorm ideas, or help you think things through.",
}


def reply_plan(text, language):
    compact = re.sub(r"[^\w\u4e00-\u9fff]", "", text.lower())
    if language == "zh":
        compact = re.sub(r"^(?:洛洛|落落|珞珞|洛罗|罗罗)", "", compact)
        if re.fullmatch(r"你+们?(?:能|会|可以)?(?:做什么|干什么|做些什么|帮我做什么)(?:呀|啊|呢|吗)?", compact):
            return "capabilities", CAPABILITIES[language]
        if any(phrase in compact for phrase in ("你是谁", "你的名字", "叫什么", "介绍自己")):
            return "name", "我叫洛洛，是通过本地显卡生成的数字人。"
        if any(phrase in compact for phrase in ("几点", "什么时间")):
            now = datetime.datetime.now()
            return "time", f"现在是{now.hour}点{now.minute}分。"
        if compact in ("你好", "您好", "嗨", "哈喽"):
            return "hello", "你好，很高兴见到你。"
        if compact in ("谢谢", "谢谢你", "感谢"):
            return "thanks", "不客气。"
        return None
    if compact in ("whatcanyoudo", "howcanyouhelp", "whatcanyouhelpwith"):
        return "capabilities", CAPABILITIES[language]
    if any(phrase in compact for phrase in ("whatsyourname", "whatisyourname", "whoareyou", "introduceyourself")):
        return "name", "I'm Lola, an avatar generated on a local graphics card."
    if any(phrase in compact for phrase in ("whattime", "currenttime")):
        now = datetime.datetime.now()
        return "time", f"It's {now:%I:%M %p}."
    if compact in ("hi", "hello", "heythere", "helloagain"):
        return "hello", "Hi, it's nice to see you."
    if compact in ("thanks", "thankyou"):
        return "thanks", "You're welcome."
    return None


class NativeWorker:
    def __init__(self, config):
        self.config = config
        self.process = None
        self.lock = asyncio.Lock()

    async def start(self):
        config = self.config
        weights = config.models / "upscale_models/nanovsr_644k_x4.safetensors"
        command = [str(config.engine), "--live-worker", "--model-root", str(config.models), "--image", str(config.image),
                   "--avatar-size", "288", "480", "--nanovsr", str(weights), "--upscale", "2", "--output", str(config.work),
                   "--cache-backbone-bf16", "--cache-text-bf16", "--prompt",
                   "Locked tripod portrait. Keep the face centered at a constant size and the background still. "
                   "Relaxed posture, with very small head movements, natural blinks and subtle breathing."]
        with (config.work / "native.log").open("ab", buffering=0) as log:
            self.process = await asyncio.create_subprocess_exec(
                *command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=log,
                env={**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
            )
        ready = await asyncio.wait_for(self.message(), 360)
        if (ready.get("event"), ready.get("width"), ready.get("height"), ready.get("fps")) != ("ready", WIDTH, HEIGHT, FPS):
            raise RuntimeError("Unexpected Vidu worker configuration")

    async def message(self):
        line = await self.process.stdout.readline()
        if not line:
            raise RuntimeError("Vidu worker exited. See native.log in the work directory.")
        return json.loads(line)

    async def generate(self, *, duration, audio=None, seed=42, receive, started=None):
        async with self.lock:
            request = {"duration": duration, "quiet": audio is None, "seed": seed}
            if audio is not None:
                request["audio"] = str(audio)
            self.process.stdin.write((json.dumps(request) + "\n").encode())
            await self.process.stdin.drain()
            if started:
                started(round(duration * FPS))
            while True:
                message = await self.message()
                if message["event"] == "error":
                    raise RuntimeError(message["message"])
                if message["event"] == "done":
                    return message
                count = message.get("count", 0)
                frame_bytes = WIDTH * HEIGHT * 3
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
        self.idle = idle + idle[-2:0:-1]
        self.origin = time.monotonic() + 0.15
        self.timeline = {}
        self.tail = 0
        self.held_frame = None

    def current(self):
        return max(0, int((time.monotonic() - self.origin) * FPS))

    def append(self, frames, *, continuation=False):
        now = self.current()
        start = max(self.tail, now + (1 if continuation else START_LEAD_FRAMES))
        gap = start - self.tail if continuation else 0
        if gap and self.held_frame is not None:
            for index in range(self.tail, start):
                self.timeline[index] = self.held_frame
        self.tail = start
        for frame in frames:
            self.timeline[self.tail] = frame
            self.tail += 1
        return start, gap

    def interrupt(self):
        current = self.current()
        for index in tuple(self.timeline):
            if index >= current + 1:
                del self.timeline[index]
        self.tail = current + 1
        self.held_frame = None

    def frame(self, index):
        for old in tuple(self.timeline):
            if old < index - 12:
                del self.timeline[old]
        if self.held_frame is not None and index >= self.tail:
            return self.held_frame
        return self.timeline.get(index, self.idle[index % len(self.idle)])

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
        frame = av.VideoFrame.from_ndarray(np.frombuffer(rgb, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3), format="rgb24")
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
        self.video.width, self.video.height, self.video.pix_fmt = WIDTH, HEIGHT, "yuv420p"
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
        video = av.VideoFrame.from_ndarray(np.frombuffer(rgb, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3), format="rgb24")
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
    window_interval: float = 0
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
        self.pending_dialogue = None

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

    def release(self, turn):
        if self.closed or turn.stale or not turn.accepted or not turn.frames:
            return
        first = not turn.frames_at_start
        if first:
            remaining = math.ceil((turn.expected_frames - turn.received_frames) / WINDOW_FRAMES)
            if remaining > 0 and not turn.done:
                media_window = WINDOW_FRAMES / FPS
                interval = max(media_window, turn.window_interval * 1.1) if turn.window_interval else 0.65
                required = 0.12 + interval + (remaining - 1) * (interval - media_window)
                if (len(turn.frames) + START_LEAD_FRAMES) / FPS < required:
                    return
            turn.frames_at_start = len(turn.frames)
        start, gap = self.playback.append(turn.frames, continuation=not first)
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
            else:
                turn.window_interval = max(turn.window_interval, now - turn.last_window_at)
            turn.last_window_at = now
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
                result = await self.service.render_speech(self.language, turn.plan[1], 42, receive, started)
            turn.done = True
            self.release(turn)
            if not turn.stale:
                self.send("rendered", turn=turn.number, vidu_ms=round(result["seconds"] * 1000), frames=result["frames"],
                          underrun_frames=turn.underrun_frames)
                LOG.info("Reply %s/%s generated %s frames in %.3fs; %s buffered at start, %s held frames",
                         self.language, turn.plan[0], result["frames"], result["seconds"], turn.frames_at_start, turn.underrun_frames)
        except Exception as error:
            if self.current_turn is turn:
                self.playback.held_frame = None
            LOG.exception("Avatar render failed")
            self.send("error", message=str(error))

    def begin(self):
        if self.pending_dialogue:
            self.pending_dialogue.cancel()
        if self.current_turn:
            if self.current_turn.accepted and not self.current_turn.done:
                LOG.info("Avatar %s turn %s superseded by recognized speech", self.language, self.current_turn.number)
            self.current_turn.stale = True
            self.current_turn.frames.clear()
        self.playback.interrupt()
        self.turn_count += 1
        self.current_turn = Turn(self.turn_count)
        self.send("listening", turn=self.turn_count)

    def partial(self, transcript, speaking):
        if not transcript:
            return
        turn = self.current_turn
        self.send("partial", transcript=transcript, turn=turn.number)
        if self.dialogue:
            return
        plan = reply_plan(transcript, self.language)
        if (speaking and plan is not None and turn.plan is None and plan == turn.candidate
                and (self.language, plan[1]) not in self.service.quick_replies):
            turn.plan = plan
            self.spawn(self.render(turn))
        turn.candidate = plan

    async def answer(self, turn):
        started = time.monotonic()
        messages = [{"role": "system", "content": DIALOGUE_PROMPTS[self.language]}, *self.history,
                    {"role": "user", "content": turn.transcript}]
        try:
            turn.plan = "chat", await self.dialogue.complete(messages)
        except DialogueError as error:
            turn.plan = reply_plan(turn.transcript, self.language) or ("clarify", FALLBACKS[self.language])
            self.send("llm_fallback", turn=turn.number, message=f"{error} 已使用内置回复。")
        finally:
            self.pending_dialogue = None
        dialogue_ms = round((time.monotonic() - started) * 1000)
        if self.closed or turn.stale:
            return
        self.send("reply_text", turn=turn.number, reply=turn.plan[1], dialogue_ms=dialogue_ms)
        LOG.info("Avatar %s turn %s dialogue=%s in %sms", self.language, turn.number, turn.plan[0], dialogue_ms)
        await self.render(turn)

    def finish(self, transcript, speech_end, speech_samples):
        turn = self.current_turn
        speech_ms = round(speech_samples * 1000 / ASR_RATE)
        if not transcript.strip():
            turn.stale = True
            turn.frames.clear()
            self.send("unrecognized", turn=turn.number, speech_ms=speech_ms)
            return
        started = time.monotonic()
        final = None if self.dialogue else reply_plan(transcript, self.language) or ("clarify", FALLBACKS[self.language])
        if turn.plan is not None and turn.plan != final:
            turn.stale = True
            turn.frames.clear()
            turn = self.current_turn = Turn(turn.number)
        turn.endpoint = started
        turn.speech_end = speech_end
        turn.transcript = transcript
        turn.accepted = True
        LOG.info("Avatar %s turn %s confirmed intent=%s", self.language, turn.number, final[0] if final else "chat")
        self.send("endpoint", transcript=transcript, turn=turn.number, speech_end_clock_ms=speech_end * 1000,
                  endpoint_detection_ms=round((turn.endpoint - speech_end) * 1000), speech_ms=speech_ms,
                  reusing_speculation=turn.plan is not None)
        if final is None:
            self.pending_dialogue = self.spawn(self.answer(turn))
            return
        self.send("reply_text", turn=turn.number, reply=final[1], dialogue_ms=round((time.monotonic() - started) * 1000))
        if turn.plan is None:
            turn.plan = final
            self.spawn(self.render(turn))
        else:
            self.release(turn)

    async def microphone(self, packets):
        recognizer = KaldiRecognizer(self.service.asr[self.language], ASR_RATE)
        resampler = av.AudioResampler(format="s16", layout="mono", rate=ASR_RATE)
        preroll = bytearray()
        onset = 0
        onset_silence = 0
        heard = 0
        silence = 0
        speech_end = 0
        partial_at = 0
        sentences = []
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
                voiced = np.sqrt(np.mean(sample.astype(np.float32) ** 2)) > 300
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
                    await asyncio.to_thread(recognizer.Reset)
                    if preroll:
                        await asyncio.to_thread(recognizer.AcceptWaveform, bytes(preroll))
                        preroll.clear()
                    sentences = []
                    heard = onset - len(sample)
                    partial_at, silence = 0, 0
                    turn_started = False
                    previous_partial = ""
                heard += len(sample)
                silence = 0 if voiced else silence + len(sample)
                if await asyncio.to_thread(recognizer.AcceptWaveform, raw):
                    sentences.append(json.loads(recognizer.Result()).get("text", ""))
                if heard - partial_at >= ASR_RATE // 6:
                    partial_at = heard
                    text = " ".join((*sentences, json.loads(recognizer.PartialResult()).get("partial", ""))).strip()
                    if text and not turn_started:
                        reply_active = self.playback.tail > self.playback.current() or (
                            self.current_turn is not None and self.current_turn.accepted and not self.current_turn.done)
                        if not reply_active or text == previous_partial:
                            self.begin()
                            turn_started = True
                    if turn_started:
                        self.partial(text, silence < int(0.35 * ASR_RATE))
                    previous_partial = text
                if silence >= int(0.55 * ASR_RATE) or heard >= 12 * ASR_RATE:
                    result = await asyncio.to_thread(recognizer.FinalResult)
                    sentences.append(json.loads(result).get("text", ""))
                    text = " ".join(sentences).strip()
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
        if self.pending_dialogue:
            self.pending_dialogue.cancel()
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
        self.asr, self.voices, self.intro = {}, {}, {}
        self.quick_replies = {}
        self.idle = []
        self.session = None
        self.turn_lock = asyncio.Lock()
        self.dialogue_tests = asyncio.Semaphore(2)
        self.phase = "loading"
        self.error = None

    async def render_speech(self, language, text, seed, receive, started=None):
        def speech_file(directory):
            source, target = Path(directory) / "voice.wav", Path(directory) / "drive.wav"
            with wave.open(str(source), "wb") as output:
                self.voices[language].synthesize_wav(text, output)
            with wave.open(str(source), "rb") as audio:
                duration = audio.getnframes() / audio.getframerate()
            duration = min(12, max(1, math.ceil((duration + 0.20) * 2) / 2))
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(source), "-af", "apad", "-ac", "2", "-ar", str(RATE),
                            "-t", str(duration), str(target)], check=True)
            with wave.open(str(target), "rb") as audio:
                samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
            audible = np.flatnonzero(np.abs(samples.astype(np.int32)) > 256)
            audio_start = (int(audible[0]) // 2 / RATE if audible.size else 0) + NATIVE_AUDIO_LEAD_FRAMES / FPS
            return target, duration, audio_start

        with tempfile.TemporaryDirectory(dir=self.config.work, prefix="speech-") as directory:
            speech_started = time.monotonic()
            target, duration, audio_start = await asyncio.to_thread(speech_file, directory)
            tts_ms = round((time.monotonic() - speech_started) * 1000)
            on_started = (lambda frames: started(frames, audio_start, tts_ms)) if started else None
            return await self.worker.generate(duration=duration, audio=target, seed=seed, receive=receive, started=on_started)

    async def warmup(self):
        try:
            await self.worker.start()
            self.phase = "generating_idle"
            measured = await self.worker.generate(duration=2, seed=43, receive=self.idle.extend)
            LOG.info("Generated silent motion in %.3fs", measured["seconds"])
            for language in self.config.language:
                model, voice, introduction = LANGUAGES[language]
                self.asr[language] = await asyncio.to_thread(Model, str(self.config.speech / model))
                self.voices[language] = await asyncio.to_thread(PiperVoice.load, self.config.speech / voice)
                self.phase = "generating_intro"
                self.intro[language] = []
                elapsed = await self.render_speech(language, introduction, 42, self.intro[language].extend)
                LOG.info("Generated %s introduction in %.3fs", language, elapsed["seconds"])
                self.phase = "generating_quick_replies"
                for reply in (CAPABILITIES[language], FALLBACKS[language]):
                    frames, onset = [], []
                    await self.render_speech(language, reply, 42, frames.extend,
                                             lambda _frames, audio_start, _tts_ms: onset.append(audio_start))
                    self.quick_replies[language, reply] = (frames, onset[0])
            self.phase = "ready"
        except Exception as error:
            self.phase, self.error = "error", str(error)
            LOG.exception("Avatar warmup failed")

    async def status(self, _request):
        return web.json_response({"phase": self.phase, "error": self.error, "languages": self.config.language,
                                  "busy": self.session is not None, "proxy_origins": self.config.allowed_origin,
                                  "server_clock_ms": time.monotonic() * 1000}, headers={"Cache-Control": "no-store"})

    def check_origin(self, request):
        origin = request.headers.get("Origin")
        if origin and origin != f"{request.scheme}://{request.host}" and origin not in self.config.allowed_origin:
            raise web.HTTPForbidden(text="Avatar origin is not allowed")

    def parse_dialogue(self, payload):
        return DialogueConfig.parse(payload, self.config.allowed_llm_origin)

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
        self.session = Session(self, language, socket=socket, dialogue=dialogue)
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
                        session.dialogue = self.parse_dialogue(json.loads(message.data))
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
    for argument in ("engine", "models", "image", "speech", "work"):
        parser.add_argument(f"--{argument}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8894)
    parser.add_argument("--allowed-origin", action="append", default=[], help="Allow an external page origin served through a reverse proxy. Repeat for additional origins.")
    parser.add_argument("--language", nargs="+", choices=LANGUAGES, default=["zh", "en"])
    parser.add_argument("--allowed-llm-origin", action="append", type=lambda value: URL(value).origin(), default=[],
                        help="Allow a trusted private HTTP(S) origin for Chat Completions")
    parser.add_argument("--dist", type=Path, default=Path(__file__).resolve().parents[1] / "dist")
    config = parser.parse_args()
    config.work.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    SetLogLevel(-1)
    service = Service(config)
    app = web.Application(client_max_size=96 * 1024)

    async def lifetime(_app):
        warmup = asyncio.create_task(service.warmup())
        yield
        warmup.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await warmup
        if service.session:
            await service.session.close()
        await service.worker.close()

    async def index(_request):
        return web.FileResponse(config.dist / "index.html")

    async def poster(_request):
        return web.FileResponse(config.image)

    async def shutdown(_app):
        if service.session:
            await service.session.close()

    app.cleanup_ctx.append(lifetime)
    app.on_shutdown.append(shutdown)
    app.router.add_get("/api/avatar-live/status", service.status)
    app.router.add_post("/api/avatar-live/llm/test", service.test_dialogue)
    app.router.add_get("/api/avatar-live/poster", poster)
    app.router.add_post("/api/avatar-live/offer", service.offer)
    app.router.add_get("/api/avatar-live/stream", service.stream)
    app.router.add_get("/", index)
    app.router.add_get("/avatar-live.html", index)
    app.router.add_static("/assets", config.dist / "assets")
    web.run_app(app, host=config.host, port=config.port, access_log_format='%a %t "%r" %s %b')


if __name__ == "__main__":
    main()
