"""Service settings. Every field can be overridden from the environment as AD_<FIELD_NAME> (e.g. AD_MARGIN_SEC=0.3)."""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class Settings:
    # pauses (stage 4)
    margin_sec: float = 0.25          # kept clear of speech on each side of a pause
    min_pause_sec: float = 1.2        # shorter pauses are skipped (listed in skipped_gaps)
    max_slot_sec: float = 8.0         # longer pieces are split into several slots
    breath_sec: float = 0.3           # silence between two slots in one pause
    lookback_sec: float = 4.0         # the first slot of a pause may describe what happened this long before it
    join_speech_sec: float = 0.0      # speech closer than this is treated as one run
    # shots / scenes (stage 3)
    shot_threshold: float = 27.0      # PySceneDetect ContentDetector, per shot
    scene_threshold: float = 45.0     # coarser pass whose cuts start a new scene (to be tuned)
    # frames (stage 5)
    frames_per_slot: int = 3
    frame_max_side: int = 512
    # downloads (stage 1)
    max_video_bytes: int = 2_000_000_000
    max_asr_bytes: int = 20_000_000
    download_retries: int = 3
    download_timeout_sec: float = 60.0
    # transcript vs video length
    duration_tolerance_sec: float = 2.0

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, **overrides) -> "Settings":
        env = os.environ if env is None else env
        values = {}
        for f in dataclasses.fields(cls):
            raw = env.get(f"AD_{f.name.upper()}")
            if raw is not None:
                values[f.name] = type(f.default)(raw)
        values.update(overrides)
        return cls(**values)
