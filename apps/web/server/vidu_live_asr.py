"""SenseVoice-Small-INT8 ONNX Runtime speech recognizer for the live avatar demo."""

from pathlib import Path
import threading

import numpy as np
import onnxruntime

SAMPLE_RATE = 16000
FRAME_LEN = int(0.025 * SAMPLE_RATE)    # 400 samples (25 ms)
FRAME_SHIFT = int(0.010 * SAMPLE_RATE)  # 160 samples (10 ms)
N_FFT = 512
N_MELS = 80
BLANK_ID = 0
QUERY_TOKENS = 4


def _build_mel_filterbank(sample_rate=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS):
    """Kaldi-compatible 80-bin mel filterbank covering 20 Hz .. Nyquist."""
    def hz_to_mel(hz):
        return 1127.0 * np.log(1.0 + hz / 700.0)

    def mel_to_hz(mel):
        return 700.0 * (np.exp(mel / 1127.0) - 1.0)

    mels = np.linspace(hz_to_mel(20.0), hz_to_mel(sample_rate / 2.0), n_mels + 2)
    mel_hz = mel_to_hz(mels)
    fft_freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(n_mels):
        left, center, right = mel_hz[m], mel_hz[m + 1], mel_hz[m + 2]
        up = (fft_freqs - left) / (center - left)
        down = (right - fft_freqs) / (right - center)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb


def _load_tokens(path: Path):
    tokens = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split(" ")
            if len(parts) >= 2:
                tokens[int(parts[-1])] = " ".join(parts[:-1])
    return tokens


class SenseVoiceAsr:
    """Thread-safe CPU ONNX Runtime wrapper around `sensevoice-small-int8`."""

    def __init__(self, model_dir, num_threads=4):
        model_dir = Path(model_dir)
        model_path = model_dir / "model.int8.onnx"
        if not model_path.is_file():
            model_path = model_dir / "model.onnx"
        tokens_path = model_dir / "tokens.txt"
        if not model_path.is_file() or not tokens_path.is_file():
            raise FileNotFoundError(f"SenseVoice model files not found in {model_dir}")

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = num_threads
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self.session = onnxruntime.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        meta = self.session.get_modelmeta().custom_metadata_map
        self.neg_mean = np.array([float(v) for v in meta["neg_mean"].split(",")], dtype=np.float32)
        self.inv_stddev = np.array([float(v) for v in meta["inv_stddev"].split(",")], dtype=np.float32)
        self.lfr_m = int(meta.get("lfr_window_size", 7))
        self.lfr_n = int(meta.get("lfr_window_shift", 6))
        self.lang_ids = {
            "auto": int(meta.get("lang_auto", 0)),
            "zh": int(meta.get("lang_zh", 3)),
            "en": int(meta.get("lang_en", 4)),
        }
        self.text_norm_id = int(meta.get("with_itn", 14))
        self.tokens = _load_tokens(tokens_path)
        self.mel_fb = _build_mel_filterbank()
        self.povey_win = (np.hanning(FRAME_LEN + 2)[1:-1] ** 0.85).astype(np.float32)
        self._lock = threading.Lock()

    def _extract_features(self, pcm16: np.ndarray) -> np.ndarray:
        # SenseVoice ONNX metadata sets normalize_samples=0, so keep int16 amplitude scale.
        sig = pcm16.astype(np.float32)
        if sig.size < FRAME_LEN:
            return np.zeros((0, self.neg_mean.size), dtype=np.float32)
        n_frames = 1 + (sig.size - FRAME_LEN) // FRAME_SHIFT
        idx = np.arange(FRAME_LEN)[None, :] + np.arange(n_frames)[:, None] * FRAME_SHIFT
        frames = sig[idx]
        frames = frames - frames.mean(axis=1, keepdims=True)
        frames[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]
        frames[:, 0] *= 1.0 - 0.97
        frames *= self.povey_win[None, :]
        spec = np.fft.rfft(frames, n=N_FFT)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        feats = np.log(np.maximum(power @ self.mel_fb.T, np.finfo(np.float32).eps))

        t_frames = feats.shape[0]
        t_lfr = int(np.ceil(t_frames / self.lfr_n))
        left_pad = np.tile(feats[0], ((self.lfr_m - 1) // 2, 1))
        padded = np.vstack([left_pad, feats])
        chunks = []
        for i in range(t_lfr):
            start = i * self.lfr_n
            chunk = padded[start:start + self.lfr_m]
            if chunk.shape[0] < self.lfr_m:
                tail = np.tile(padded[-1], (self.lfr_m - chunk.shape[0], 1))
                chunk = np.vstack([chunk, tail])
            chunks.append(chunk.reshape(-1))
        lfr = np.stack(chunks, axis=0).astype(np.float32)
        return (lfr + self.neg_mean) * self.inv_stddev

    def transcribe(self, pcm_bytes: bytes, language: str = "auto") -> str:
        """Decode 16 kHz mono int16 PCM bytes into text."""
        if not pcm_bytes:
            return ""
        pcm16 = np.frombuffer(pcm_bytes, dtype="<i2")
        feats = self._extract_features(pcm16)
        if feats.shape[0] == 0:
            return ""
        lang_id = self.lang_ids.get(language, self.lang_ids["auto"])
        inputs = {
            "x": feats[None, :, :],
            "x_length": np.array([feats.shape[0]], dtype=np.int32),
            "language": np.array([lang_id], dtype=np.int32),
            "text_norm": np.array([self.text_norm_id], dtype=np.int32),
        }
        with self._lock:
            logits = self.session.run(None, inputs)[0][0]
        ids = np.argmax(logits, axis=-1)
        pieces = []
        prev = -1
        for token_id in ids[QUERY_TOKENS:]:
            idx = int(token_id)
            if idx != prev and idx != BLANK_ID:
                tok = self.tokens.get(idx, "")
                if not (tok.startswith("<|") and tok.endswith("|>")):
                    pieces.append(tok)
            prev = idx
        return "".join(pieces).replace("\u2581", " ").strip()
