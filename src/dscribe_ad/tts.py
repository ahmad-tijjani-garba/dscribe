"""Stage 8: measure how long each Thai line takes to say, with the same voice the downstream TTS uses.

VachanaTTS (voices VIZINTZOR/VachanaTTS, MIT; ONNX, CPU only, 22,050 Hz) through its `vachanatts` package, as in
avdesc v0.5. Only the length is kept; the audio is thrown away. Speed is VITS `length_scale = 1 / speed`, which
shortens speech less than its factor: measured on LANTA (2026-11-26), a 3.08 s line took 2.88 s at 1.15x (6.4%
shorter, not 13%). So lengths are always measured at the speed that will be used, never divided by it.
`noise_w_scale = 0` removes the random variation in the duration predictor, so a line always measures the same.
Lengths are cached per (text, speed).

Threads: the ONNX session uses as many threads as the container may really use (cgroup CPU quota), not the number
of cores the host shows. vachanatts opens its session with default options, which on Replicate's CPU machines
started one thread per host core and made each line take ~7.7 s instead of ~0.15 s (2026-11-26).
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Protocol

VOICES = ("th_f_1", "th_f_2", "th_m_1", "th_m_2")
CHUNK_PAUSE_SEC = 0.12     # silence vachanatts' sentence chunks are joined with (as in avdesc v0.5)
log = logging.getLogger("dscribe_ad.tts")


def cpu_limit(root: str | Path = "/sys/fs/cgroup") -> tuple[int, int]:
    """(CPUs this process may really use, CPUs the machine shows). The first is the smallest of the CPU affinity
    and the cgroup quota (v2 cpu.max or v1 cfs_quota_us / cfs_period_us), at least 1."""
    shown = os.cpu_count() or 1
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else shown
    root = Path(root)
    try:
        quota, period = (root / "cpu.max").read_text().split()[:2]
        if quota != "max":
            n = min(n, max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    try:
        quota = int((root / "cpu" / "cpu.cfs_quota_us").read_text())
        period = int((root / "cpu" / "cpu.cfs_period_us").read_text())
        if quota > 0 and period > 0:
            n = min(n, max(1, quota // period))
    except (OSError, ValueError):
        pass
    return max(1, n), shown


class Voice(Protocol):
    name: str

    def seconds(self, text: str, speed: float = 1.0) -> float: ...


class VoiceError(RuntimeError):
    pass


class VachanaVoice:
    def __init__(self, voice_dir: str | Path, voice: str = "th_f_1", noise_scale: float = 0.667,
                 noise_w_scale: float = 0.0, threads: int = 0):
        if voice not in VOICES:
            raise VoiceError(f"unknown voice {voice!r}; choose one of {', '.join(VOICES)}")
        d = Path(voice_dir) / "voices"
        self.onnx, self.config = d / f"{voice}.onnx", d / "speaker_config.json"
        if not self.onnx.exists() or not self.config.exists():
            raise VoiceError(f"voice files missing: {self.onnx.name} / speaker_config.json in {d}")
        self.name, self.noise_scale, self.noise_w_scale = voice, noise_scale, noise_w_scale
        self.threads = threads                     # 0 = as many as the container may use (cpu_limit)
        self._voice = None
        self._cache: dict[tuple[str, float], float] = {}
        self.synthesised, self.synth_seconds = 0, 0.0

    def _load(self):
        if self._voice is None:
            try:
                from vachanatts.voice import Voice as _V
            except ImportError as e:
                raise VoiceError("the vachanatts package is not installed") from e
            import onnxruntime

            allowed, shown = cpu_limit()
            n = self.threads if self.threads > 0 else allowed
            v = _V.load(self.onnx, self.config)
            opts = onnxruntime.SessionOptions()
            opts.intra_op_num_threads, opts.inter_op_num_threads = n, 1
            opts.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
            v.session = onnxruntime.InferenceSession(str(self.onnx), sess_options=opts,
                                                     providers=["CPUExecutionProvider"])
            log.info("voice %s: %d threads (CPUs allowed %d, machine shows %d)", self.name, n, allowed, shown)
            self._voice = v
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
            t0 = time.perf_counter()
            x, sr = self.audio(key[0], speed)
            self.synth_seconds += time.perf_counter() - t0
            self.synthesised += 1
            self._cache[key] = round(len(x) / sr, 3)
        return self._cache[key]


def voice_dir_default() -> str:
    return os.environ.get("AD_VOICE_DIR", "/opt/vachana")
