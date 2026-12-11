"""MOSS-TTS-Nano speech synthesis through onnxruntime.

The model generates discrete audio tokens one frame at a time and a separate codec graph
turns those tokens into a waveform. A frame carries 16 RVQ codes and decodes to 3840
samples, so the frame rate is 12.5 Hz and the output is 48 kHz stereo — the rate the
driving track already uses, so nothing here resamples.

A voice is not a speaker id. It is a stretch of reference audio, already encoded to codes,
spliced into the prompt ahead of the text; the model continues in that voice. The built-in
voices ship precomputed in the manifest, so picking one costs nothing at run time.

Sampling (temperature, top-k, top-p, repetition penalty) is compiled into the sampler graph
as constants. The host only supplies uniform random numbers, so there is no knob to expose;
changing any of it would mean re-exporting the model.
"""

import argparse
import json
import logging
import os
import re
import subprocess
import tempfile
import threading
import uuid
import wave
from pathlib import Path

import numpy as np
import onnxruntime
import sentencepiece
import yaml

LOG = logging.getLogger("vidu-live")

SAMPLE_RATE = 48000
SAMPLES_PER_FRAME = 3840
CHANNELS = 2
LAYERS = 12
CODEBOOKS = 16
ROW_WIDTH = 1 + CODEBOOKS
AUDIO_PAD = 1024
MAX_NEW_FRAMES = 375
MIN_CLONE_SECONDS = 1.0
MAX_CLONE_SECONDS = 15.0
# Text is generated in chunks; a chunk longer than this many tokens loses prosody and can
# run past the frame budget.
CHUNK_TOKENS = 75
SENTENCE_BREAKS = ".!?;。！？；"
GAP_SECONDS_SHORT = 0.40
GAP_SECONDS_LONG = 0.24
CJK = re.compile(r"[㐀-鿿豈-﫿＀-￯]")


class MossTts:
    """Loaded MOSS graphs plus the voice catalogue. Synthesis is serialized by a lock."""

    def __init__(self, root, providers=None):
        self.root = root
        tts_dir = root / "MOSS-TTS-Nano-100M-ONNX"
        codec_dir = root / "MOSS-Audio-Tokenizer-Nano-ONNX"
        self.manifest = json.loads((tts_dir / "browser_poc_manifest.json").read_text())
        self.meta = json.loads((tts_dir / "tts_browser_onnx_meta.json").read_text())
        descriptor = yaml.safe_load((root / "model.yaml").read_text()) if (root / "model.yaml").is_file() else {}
        self.tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(tts_dir / "tokenizer.model"))

        tokens = self.meta["model_config"]
        self.audio_start = tokens["audio_start_token_id"]
        self.audio_end = tokens["audio_end_token_id"]
        self.user_slot = tokens["audio_user_slot_token_id"]
        self.assistant_slot = tokens["audio_assistant_slot_token_id"]
        templates = self.manifest["prompt_templates"]
        self.prefix = templates["user_prompt_prefix_token_ids"]
        self.after_reference = templates["user_prompt_after_reference_token_ids"]
        self.assistant_prefix = templates["assistant_prompt_prefix_token_ids"]

        if hasattr(onnxruntime, "preload_dlls"):
            try:
                onnxruntime.preload_dlls(cuda=True, cudnn=True)
            except Exception as error:
                LOG.debug("onnxruntime.preload_dlls skipped: %s", error)
        self.providers = providers or self.preferred_providers()
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3
        # Left to itself onnxruntime pins one thread per core and logs a pthread_setaffinity_np
        # failure for each: inside a container the allowed CPU set is narrower than the core
        # count it reads. Naming the thread count suppresses the pinning, as the error says.
        options.intra_op_num_threads = min(4, os.cpu_count() or 4)
        options.inter_op_num_threads = 1
        load = lambda path, ep=None: onnxruntime.InferenceSession(
            str(path), sess_options=options, providers=ep or self.providers
        )
        self.prefill = load(tts_dir / "moss_tts_prefill.onnx")
        self.decode_step = load(tts_dir / "moss_tts_decode_step.onnx")
        self.sampler = load(tts_dir / "moss_tts_local_fixed_sampled_frame.onnx")
        self.codec = load(codec_dir / "moss_audio_tokenizer_decode_full.onnx")
        encoder_path = codec_dir / "moss_audio_tokenizer_encode.onnx"
        # Voice cloning encoding is infrequent; keep it on CPU so it consumes 0 MiB of GPU VRAM.
        self.codec_encoder = load(encoder_path, ["CPUExecutionProvider"]) if encoder_path.is_file() else None
        self.active_providers = self.prefill.get_providers()
        if providers is None and "CUDAExecutionProvider" in onnxruntime.get_available_providers() and \
                "CUDAExecutionProvider" not in self.active_providers:
            LOG.warning(
                "MOSS TTS CUDAExecutionProvider failed to initialize and fell back to CPU. "
                "Check LD_LIBRARY_PATH (use apps/web/run-demo.sh) and ensure onnxruntime-gpu<1.27 "
                "is installed for CUDA 12 environments (onnxruntime-gpu>=1.27 requires CUDA 13 / libcublasLt.so.13)."
            )

        self.voice_codes, self.voice_meta = {}, {}
        for entry in self.manifest["builtin_voices"]:
            key = entry.get("voice") or entry.get("name")
            if not key or "prompt_audio_codes" not in entry:
                continue
            self.voice_codes[key] = np.asarray(entry["prompt_audio_codes"], dtype=np.int32).reshape(-1, CODEBOOKS)
            self.voice_meta[key] = {"key": key, "name": entry.get("display_name", key), "group": entry.get("group", "")}
        # model.yaml curates which of the manifest's voices this deployment offers, so
        # dropping one stays a config edit rather than a code change.
        offered = descriptor.get("voices") or list(self.voice_codes)
        self.offered = [key for key in offered if key in self.voice_codes]
        self.default_voice = descriptor.get("default_voice") or (self.offered[0] if self.offered else None)
        self.lock = threading.Lock()
        LOG.info("MOSS TTS ready on %s with %d voices", ", ".join(self.active_providers), len(self.offered))

    @staticmethod
    def preferred_providers():
        available = onnxruntime.get_available_providers()
        if "CUDAExecutionProvider" in available:
            # kSameAsRequested avoids ORT's BFC arena over-reserving GPU VRAM needed by Vidu.
            return [("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"}), "CPUExecutionProvider"]
        LOG.warning("onnxruntime has no CUDA provider; MOSS TTS will run on the CPU")
        return ["CPUExecutionProvider"]

    def voices(self):
        return [self.voice_meta[key] for key in self.offered]

    def encode_waveform(self, waveform):
        """Encode a [2, samples] float32 48 kHz waveform into [frames, 16] RVQ codes."""
        if self.codec_encoder is None:
            raise RuntimeError("Audio tokenizer encoder graph is missing")
        audio = np.asarray(waveform, dtype=np.float32)
        if audio.ndim != 2 or audio.shape[0] != CHANNELS:
            raise ValueError(f"Expected [{CHANNELS}, samples] waveform, got {audio.shape}")
        max_samples = round(MAX_CLONE_SECONDS * SAMPLE_RATE)
        if audio.shape[1] > max_samples:
            audio = audio[:, :max_samples]
        min_samples = round(MIN_CLONE_SECONDS * SAMPLE_RATE)
        if audio.shape[1] < min_samples:
            raise ValueError(f"Reference audio must be at least {MIN_CLONE_SECONDS:.0f}s")
        audio = np.clip(audio, -1.0, 1.0)
        with self.lock:
            codes, lengths = self.codec_encoder.run(
                None,
                {
                    "waveform": audio[None],
                    "input_lengths": np.asarray([audio.shape[1]], dtype=np.int32),
                },
            )
        count = int(lengths[0])
        if count <= 0:
            raise RuntimeError("Encoded reference audio produced no frames")
        return np.asarray(codes[0, :count], dtype=np.int32).reshape(-1, CODEBOOKS)

    def register_voice(self, key, name, codes, group="custom"):
        """Register or replace a voice entry from precomputed [frames, 16] RVQ codes."""
        codes_array = np.asarray(codes, dtype=np.int32).reshape(-1, CODEBOOKS)
        if not len(codes_array):
            raise ValueError("Voice codes cannot be empty")
        with self.lock:
            self.voice_codes[key] = codes_array
            self.voice_meta[key] = {"key": key, "name": name, "group": group}
            if key not in self.offered:
                self.offered.append(key)
        return self.voice_meta[key]

    def normalize(self, text):
        """Match the reference's light normalization: the model is sensitive to a missing
        terminal punctuation mark, which it hears as an unfinished sentence."""
        text = re.sub(r"\s+", " ", text.replace("\r", " ").replace("\n", " ")).strip()
        if not text:
            return text
        if CJK.search(text):
            if text[-1] not in SENTENCE_BREAKS + "，、“”‘’）》":
                text += "。"
        else:
            if text[0].islower():
                text = text[0].upper() + text[1:]
            if text[-1].isalnum():
                text += "."
        return text

    def chunks(self, text):
        """Split into chunks of at most CHUNK_TOKENS tokens, preferring sentence ends."""
        sentences, current = [], ""
        for character in text:
            current += character
            if character in SENTENCE_BREAKS:
                sentences.append(current)
                current = ""
        if current.strip():
            sentences.append(current)
        result, pending = [], ""
        for sentence in sentences or [text]:
            candidate = pending + sentence
            if pending and len(self.tokenizer.encode(candidate)) > CHUNK_TOKENS:
                result.append(pending)
                pending = sentence
            else:
                pending = candidate
        if pending.strip():
            result.append(pending)
        return result

    def _prompt_rows_for_codes(self, text, reference_codes):
        """Build the [rows, 17] prompt: column 0 is text, columns 1..16 are the codebooks."""
        rows = []
        text_row = lambda token: [token] + [AUDIO_PAD] * CODEBOOKS
        rows.extend(text_row(token) for token in self.prefix)
        rows.append(text_row(self.audio_start))
        rows.extend([self.user_slot, *frame] for frame in reference_codes)
        rows.append(text_row(self.audio_end))
        rows.extend(text_row(token) for token in self.after_reference)
        rows.extend(text_row(token) for token in self.tokenizer.encode(text))
        rows.extend(text_row(token) for token in self.assistant_prefix)
        rows.append(text_row(self.audio_start))
        return np.asarray(rows, dtype=np.int32)[None]

    def prompt_rows(self, text, voice):
        return self._prompt_rows_for_codes(text, self.voice_codes[voice])

    def generate_codes(self, text, reference_codes, rng):
        """Run prefill then the frame loop, returning [frames, 16] audio codes."""
        rows = self._prompt_rows_for_codes(text, reference_codes)
        outputs = self.prefill.run(None, {"input_ids": rows,
                                          "attention_mask": np.ones(rows.shape[:2], dtype=np.int32)})
        names = [output.name for output in self.prefill.get_outputs()]
        state = dict(zip(names, outputs))
        hidden = state["global_hidden"][:, -1, :]
        past = {f"past_{kind}_{layer}": state[f"present_{kind}_{layer}"]
                for layer in range(LAYERS) for kind in ("key", "value")}
        valid = np.asarray([rows.shape[1]], dtype=np.int32)

        seen = np.zeros((1, CODEBOOKS, 1024), dtype=np.int32)
        frames = []
        step_names = [output.name for output in self.decode_step.get_outputs()]
        for _ in range(MAX_NEW_FRAMES):
            should_continue, codes = self.sampler.run(
                None, {"global_hidden": hidden, "repetition_seen_mask": seen,
                       "assistant_random_u": rng.random(1).astype(np.float32),
                       "audio_random_u": rng.random((1, CODEBOOKS)).astype(np.float32)})
            if not int(should_continue[0, 0]):
                break
            frames.append(codes[0].copy())
            seen[0, np.arange(CODEBOOKS), codes[0]] = 1
            row = np.concatenate([[self.assistant_slot], codes[0]]).astype(np.int32)[None, None]
            outputs = self.decode_step.run(None, {"input_ids": row, "past_valid_lengths": valid, **past})
            state = dict(zip(step_names, outputs))
            hidden = state["global_hidden"][:, -1, :]
            past = {f"past_{kind}_{layer}": state[f"present_{kind}_{layer}"]
                    for layer in range(LAYERS) for kind in ("key", "value")}
            valid = valid + 1
        return np.asarray(frames, dtype=np.int32)

    def decode(self, codes):
        """Decode [frames, 16] codes to a [2, samples] float32 waveform."""
        if not len(codes):
            return np.zeros((CHANNELS, 0), dtype=np.float32)
        audio, _ = self.codec.run(None, {"audio_codes": codes[None],
                                         "audio_code_lengths": np.asarray([len(codes)], dtype=np.int32)})
        return audio[0]

    def _synthesize_codes(self, text, reference_codes, seed=1234):
        normalized = self.normalize(text)
        if not normalized:
            return np.zeros((CHANNELS, 0), dtype=np.float32)
        rng = np.random.default_rng(seed)
        pieces = []
        with self.lock:
            for index, chunk in enumerate(self.chunks(normalized)):
                if index:
                    words = len(chunk.split())
                    gap = GAP_SECONDS_SHORT if words <= 4 else GAP_SECONDS_LONG
                    pieces.append(np.zeros((CHANNELS, round(gap * SAMPLE_RATE)), dtype=np.float32))
                pieces.append(self.decode(self.generate_codes(self.normalize(chunk), reference_codes, rng)))
        return np.concatenate(pieces, axis=1) if pieces else np.zeros((CHANNELS, 0), dtype=np.float32)

    def synthesize_with_codes(self, text, reference_codes, seed=1234):
        """Synthesize text using explicit [frames, 16] reference RVQ codes."""
        codes_array = np.asarray(reference_codes, dtype=np.int32).reshape(-1, CODEBOOKS)
        if not len(codes_array):
            raise ValueError("Reference voice codes cannot be empty")
        return self._synthesize_codes(text, codes_array, seed=seed)

    def synthesize(self, text, voice=None, seed=1234):
        """Synthesize text in a voice, returning [2, samples] float32 at 48 kHz.

        Values can exceed +-1 and the model applies no gain, so callers clamp before
        quantizing. Long text is generated chunk by chunk with a silence gap between
        chunks, which is how the reference keeps prosody from running across sentences.
        """
        voice = voice if voice in self.voice_codes else self.default_voice
        if voice is None:
            raise RuntimeError("No MOSS voice is available")
        return self._synthesize_codes(text, self.voice_codes[voice], seed=seed)


def decode_audio_bytes(data, max_bytes=20 * 1024 * 1024):
    """Decode audio/video bytes to [2, samples] float32 at 48 kHz using ffmpeg, capped to MAX_CLONE_SECONDS."""
    if not data:
        raise ValueError("Audio upload is empty")
    if len(data) > max_bytes:
        raise ValueError("Audio upload exceeds 20 MB")
    # Write to a temporary file so containers with trailing moov atoms (e.g. MP4/MOV) are seekable.
    with tempfile.NamedTemporaryFile(suffix=".bin") as tmp:
        tmp.write(data)
        tmp.flush()
        result = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-i", tmp.name, "-vn",
                "-ac", str(CHANNELS), "-ar", str(SAMPLE_RATE),
                "-t", str(MAX_CLONE_SECONDS),
                "-f", "f32le", "pipe:1",
            ],
            capture_output=True,
            timeout=30,
        )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip() or "unsupported audio/video format"
        raise ValueError(f"Could not decode audio: {detail}")
    samples = np.frombuffer(result.stdout, dtype="<f4")
    if len(samples) < CHANNELS:
        raise ValueError("No audio track found in the uploaded file")
    return samples[: (len(samples) // CHANNELS) * CHANNELS].reshape(-1, CHANNELS).T.copy()


def write_wav_file(path, waveform):
    """Write [2, samples] float32 48 kHz waveform to a 16-bit PCM WAV file."""
    pcm = (np.clip(waveform.T, -1, 1) * 32767).astype("<i2").reshape(-1)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(CHANNELS)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm.tobytes())


def main():
    parser = argparse.ArgumentParser(description="Clone a voice or synthesize speech with MOSS-TTS-Nano ONNX.")
    parser.add_argument("--moss", type=Path, required=True, help="Path to tts/moss-tts-nano-onnx directory")
    parser.add_argument("--clone", type=Path, default=None, help="Reference audio file to clone (1-15s, longer clips are trimmed)")
    parser.add_argument("--name", default="", help="Display name for the cloned voice")
    parser.add_argument("--save-voice", type=Path, default=None, help="Save cloned voice JSON (e.g. runs/web/voices/my-voice.json)")
    parser.add_argument("--voice-file", type=Path, default=None, help="Load a previously saved cloned voice JSON")
    parser.add_argument("--voice", default=None, help="Built-in voice key")
    parser.add_argument("--text", default=None, help="Text to synthesize")
    parser.add_argument("--output", type=Path, default=None, help="Output WAV path")
    parser.add_argument("--seed", type=int, default=1234, help="Sampling seed")
    args = parser.parse_args()

    engine = MossTts(args.moss.resolve())
    voice_key = args.voice
    codes = None
    if args.clone is not None:
        waveform = decode_audio_bytes(args.clone.resolve().read_bytes(), max_bytes=100 * 1024 * 1024)
        codes = engine.encode_waveform(waveform)
        voice_key = f"custom-{uuid.uuid4().hex[:8]}"
        display_name = (args.name.strip() or args.clone.stem or "My Voice")[:40]
        engine.register_voice(voice_key, display_name, codes, group="custom")
        print(f"Cloned '{display_name}' ({len(codes)} frames, {waveform.shape[1] / SAMPLE_RATE:.2f}s)")
        if args.save_voice is not None:
            target = args.save_voice.resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = {"key": voice_key, "name": display_name, "group": "custom", "codes": codes.tolist()}
            target.write_text(json.dumps(payload), encoding="utf-8")
            print(f"Saved voice JSON to {target}")
    elif args.voice_file is not None:
        entry = json.loads(args.voice_file.resolve().read_text(encoding="utf-8"))
        voice_key = entry["key"]
        engine.register_voice(voice_key, entry["name"], entry["codes"], group=entry.get("group", "custom"))
        print(f"Loaded voice '{entry['name']}' ({voice_key})")

    if args.text:
        audio = engine.synthesize(args.text, voice=voice_key, seed=args.seed)
        out = (args.output or Path("cloned_output.wav")).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        write_wav_file(out, audio)
        print(f"Wrote {out} ({audio.shape[1] / SAMPLE_RATE:.2f}s)")


if __name__ == "__main__":
    main()
