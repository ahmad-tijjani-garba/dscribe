"""Stage 8: measure how long each Thai line takes to say, with the same voice the downstream TTS uses.

VachanaTTS (voices VIZINTZOR/VachanaTTS, MIT; ONNX, CPU only, 22,050 Hz) through its `vachanatts` package, as in
avdesc v0.5. Only the length is kept; the audio is thrown away. Speed is VITS `length_scale = 1 / speed`, which
shortens speech less than its factor: measured on LANTA (2026-11-26), a 3.08 s line took 2.88 s at 1.15x (6.4%
shorter, not 13%). So lengths are always measured at the speed that will be used, never divided by it.
`noise_w_scale = 0` removes the random variation in the duration predictor, so a line always measures the same.
Lengths are cached per (text, speed).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

VOICES = ("th_f_1", "th_f_2", "th_m_1", "th_m_2")
CHUNK_PAUSE_SEC = 0.12     # silence vachanatts' sentence chunks are joined with (as in avdesc v0.5)


class Voice(Protocol):
    name: str

    def seconds(self, text: str, speed: float = 1.0) -> float: ...


class VoiceError(RuntimeError):
    pass


class VachanaVoice:
    def __init__(self, voice_dir: str | Path, voice: str = "th_f_1", noise_scale: float = 0.667,
                 noise_w_scale: float = 0.0):
        if voice not in VOICES:
            raise VoiceError(f"unknown voice {voice!r}; choose one of {', '.join(VOICES)}")
        d = Path(voice_dir) / "voices"
        self.onnx, self.config = d / f"{voice}.onnx", d / "speaker_config.json"
        if not self.onnx.exists() or not self.config.exists():
            raise VoiceError(f"voice files missing: {self.onnx.name} / speaker_config.json in {d}")
        self.name, self.noise_scale, self.noise_w_scale = voice, noise_scale, noise_w_scale
        self._voice = None
        self._cache: dict[tuple[str, float], float] = {}

    def _load(self):
        if self._voice is None:
            try:
                from vachanatts.voice import Voice as _V
            except ImportError as e:
                raise VoiceError("the vachanatts package is not installed") from e
            self._voice = _V.load(self.onnx, self.config)
        return self._voice

    def audio(self, text: str, speed: float = 1.0):
        """Samples (float32 numpy array) and sample rate."""
        import numpy as np
        from vachanatts.config import SpeechConfig

        v = self._load()
        cfg = SpeechConfig(volume=1.0, length_scale=1.0 / speed, noise_scale=self.noise_scale,
                           noise_w_scale=self.noise_w_scale)
        sr = v.config.sample_rate
        parts = []
        for chunk in v.synthesize(" ".join(text.split()), cfg):
            parts += [np.asarray(chunk.audio_float_array, dtype=np.float32), np.zeros(int(CHUNK_PAUSE_SEC * sr), np.float32)]
        return (np.concatenate(parts[:-1]) if parts else np.zeros(0, np.float32)), sr

    def seconds(self, text: str, speed: float = 1.0) -> float:
        key = (" ".join(text.split()), round(speed, 3))
        if key not in self._cache:
            x, sr = self.audio(key[0], speed)
            self._cache[key] = round(len(x) / sr, 3)
        return self._cache[key]


def voice_dir_default() -> str:
    return os.environ.get("AD_VOICE_DIR", "/opt/vachana")
