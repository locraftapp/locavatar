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

import json
import logging
import os
import re
import threading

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

        self.providers = providers or self.preferred_providers()
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3
        # Left to itself onnxruntime pins one thread per core and logs a pthread_setaffinity_np
        # failure for each: inside a container the allowed CPU set is narrower than the core
        # count it reads. Naming the thread count suppresses the pinning, as the error says.
        options.intra_op_num_threads = min(4, os.cpu_count() or 4)
        options.inter_op_num_threads = 1
        load = lambda path: onnxruntime.InferenceSession(str(path), sess_options=options, providers=self.providers)
        self.prefill = load(tts_dir / "moss_tts_prefill.onnx")
        self.decode_step = load(tts_dir / "moss_tts_decode_step.onnx")
        self.sampler = load(tts_dir / "moss_tts_local_fixed_sampled_frame.onnx")
        self.codec = load(codec_dir / "moss_audio_tokenizer_decode_full.onnx")
        self.active_providers = self.prefill.get_providers()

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
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        LOG.warning("onnxruntime has no CUDA provider; MOSS TTS will run on the CPU")
        return ["CPUExecutionProvider"]

    def voices(self):
        return [self.voice_meta[key] for key in self.offered]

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

    def prompt_rows(self, text, voice):
        """Build the [rows, 17] prompt: column 0 is text, columns 1..16 are the codebooks."""
        rows = []
        text_row = lambda token: [token] + [AUDIO_PAD] * CODEBOOKS
        rows.extend(text_row(token) for token in self.prefix)
        rows.append(text_row(self.audio_start))
        rows.extend([self.user_slot, *frame] for frame in self.voice_codes[voice])
        rows.append(text_row(self.audio_end))
        rows.extend(text_row(token) for token in self.after_reference)
        rows.extend(text_row(token) for token in self.tokenizer.encode(text))
        rows.extend(text_row(token) for token in self.assistant_prefix)
        rows.append(text_row(self.audio_start))
        return np.asarray(rows, dtype=np.int32)[None]

    def generate_codes(self, text, voice, rng):
        """Run prefill then the frame loop, returning [frames, 16] audio codes."""
        rows = self.prompt_rows(text, voice)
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

    def synthesize(self, text, voice=None, seed=1234):
        """Synthesize text in a voice, returning [2, samples] float32 at 48 kHz.

        Values can exceed +-1 and the model applies no gain, so callers clamp before
        quantizing. Long text is generated chunk by chunk with a silence gap between
        chunks, which is how the reference keeps prosody from running across sentences.
        """
        voice = voice if voice in self.voice_codes else self.default_voice
        if voice is None:
            raise RuntimeError("No MOSS voice is available")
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
                pieces.append(self.decode(self.generate_codes(self.normalize(chunk), voice, rng)))
        return np.concatenate(pieces, axis=1) if pieces else np.zeros((CHANNELS, 0), dtype=np.float32)
