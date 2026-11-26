"""The service, stage by stage (docs/DESIGN.md, section 3).

M1 implements stages 1-5 as `plan()`: fetch, probe, shots/scenes, pauses/slots, one frame grid per slot. Writing,
the Thai check, length measurement, scheduling and the final output (stages 6-11) come in M2 and M3.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import httpx

from . import media
from .config import Settings
from .contracts import Scene, Shot, SkippedGap, Transcript
from .fetch import fetch_transcript, fetch_video
from .pauses import Gap, Slot, find_gaps, plan_slots
from .shots import shots_and_scenes

log = logging.getLogger("dscribe_ad")


@dataclass
class Plan:
    video: Path
    transcript: Transcript
    info: media.VideoInfo
    duration: float
    shots: list[Shot]
    scenes: list[Scene]
    gaps: list[Gap]
    skipped_gaps: list[SkippedGap]
    slots: list[Slot]
    grids: dict[str, Path] = field(default_factory=dict)     # slot id -> frame grid JPEG
    warnings: list[str] = field(default_factory=list)
    seconds: dict[str, float] = field(default_factory=dict)  # time per stage

    def to_dict(self) -> dict:
        return {
            "video_id": self.transcript.video_id,
            "language": self.transcript.language,
            "duration": self.duration,
            "video": asdict(self.info),
            "shots": [s.model_dump() for s in self.shots],
            "scenes": [s.model_dump() for s in self.scenes],
            "gaps": [asdict(g) for g in self.gaps],
            "skipped_gaps": [g.model_dump() for g in self.skipped_gaps],
            "slots": [{**asdict(sl), "grid": self.grids[sl.id].name if sl.id in self.grids else None}
                      for sl in self.slots],
            "warnings": self.warnings,
            "seconds": self.seconds,
        }


def plan(video_src: str | Path, asr_src: str | Path, workdir: str | Path, s: Optional[Settings] = None,
         client: Optional[httpx.Client] = None, grids: bool = True) -> Plan:
    """Stages 1-5. `workdir` receives the downloads and the frame grids."""
    s = s or Settings.from_env()
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    secs: dict[str, float] = {}
    warnings: list[str] = []

    t0 = time.perf_counter()
    transcript = fetch_transcript(asr_src, workdir, s, client)                      # 1 fetch
    video = fetch_video(video_src, workdir, s, client)
    secs["fetch"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    info = media.probe(video)                                                       # 2 probe
    duration = info.duration
    if transcript.duration and abs(transcript.duration - duration) > s.duration_tolerance_sec:
        warnings.append(f"transcript duration {transcript.duration:.1f} s differs from the video's {duration:.1f} s; "
                        "using the video's")
    last_speech = max((b for _, b in transcript.speech()), default=0.0)
    if last_speech > duration + s.duration_tolerance_sec:
        warnings.append(f"transcript has speech at {last_speech:.1f} s, after the video ends ({duration:.1f} s)")
    secs["probe"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    shots, scenes = shots_and_scenes(video, duration, s.shot_threshold, s.scene_threshold)   # 3 shots / scenes
    secs["shots"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    gaps, skipped = find_gaps(transcript, duration, s)                              # 4 pauses / slots
    slots = plan_slots(gaps, shots, s)
    secs["pauses"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    grid_paths: dict[str, Path] = {}
    if grids:                                                                       # 5 frames
        intervals = [(sh.start, sh.end) for sh in shots]
        for sl in slots:
            frames = media.extract_frames(video, media.frame_times(sl.window, intervals, s.frames_per_slot),
                                          s.frame_max_side)
            if frames:
                grid_paths[sl.id] = media.make_grid(frames, workdir / "grids" / f"{sl.id}.jpg")
            else:
                warnings.append(f"no frames could be read for slot {sl.id}")
    secs["frames"] = time.perf_counter() - t0

    p = Plan(video, transcript, info, duration, shots, scenes, gaps, skipped, slots, grid_paths, warnings,
             {k: round(v, 3) for k, v in secs.items()})
    log.info("plan: %d shots, %d scenes, %d pauses (%d skipped), %d slots", len(shots), len(scenes), len(gaps),
             len(skipped), len(slots))
    return p


def write_plan(p: Plan, out: str | Path) -> Path:
    out = Path(out)
    out.write_text(json.dumps(p.to_dict(), ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return out
