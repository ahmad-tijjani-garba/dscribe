"""Stage 3: shots and scenes (PySceneDetect ContentDetector).

Shots come from the usual threshold (27). Scenes come from a second, coarser pass: each of its cuts is snapped to the
nearest shot boundary and starts a new scene, so a scene is always a run of whole shots.
"""

from __future__ import annotations

from pathlib import Path

from .contracts import Scene, Shot

Interval = tuple[float, float]


def detect_cuts(video: str | Path, threshold: float) -> list[Interval]:
    from scenedetect import ContentDetector, detect

    def secs(tc) -> float:  # `.seconds` in scenedetect >= 0.7, get_seconds() before
        return float(tc.seconds) if hasattr(type(tc), "seconds") else tc.get_seconds()

    return [(round(secs(a), 3), round(secs(b), 3)) for a, b in detect(str(video), ContentDetector(threshold=threshold))]


def as_shots(intervals: list[Interval], duration: float) -> list[Shot]:
    """Numbered shots covering the whole video (no detected cut: one shot)."""
    if not intervals:
        return [Shot(id=1, start=0.0, end=round(duration, 3))]
    return [Shot(id=k, start=a, end=b) for k, (a, b) in enumerate(intervals, 1)]


def group_scenes(shots: list[Shot], coarse_cuts: list[float], snap_sec: float = 0.5,
                 min_scene_sec: float = 0.0) -> list[Scene]:
    """Scenes as runs of shots: a shot starts a new scene when a coarse cut lies within `snap_sec` of its start and
    the current scene has lasted at least `min_scene_sec`."""
    if not shots:
        return []
    starts_scene = {shots[0].id}
    for c in coarse_cuts:
        near = min(shots, key=lambda sh: abs(sh.start - c))
        if abs(near.start - c) <= snap_sec:
            starts_scene.add(near.id)
    scenes: list[Scene] = []
    for sh in shots:
        if sh.id in starts_scene and (not scenes or sh.start - scenes[-1].start >= min_scene_sec):
            scenes.append(Scene(id=len(scenes) + 1, start=sh.start, end=sh.end, shot_ids=[sh.id]))
        else:
            scenes[-1].end = sh.end
            scenes[-1].shot_ids.append(sh.id)
    return scenes


def shots_and_scenes(video: str | Path, duration: float, shot_threshold: float = 27.0,
                     scene_threshold: float = 55.0, min_scene_sec: float = 8.0) -> tuple[list[Shot], list[Scene]]:
    shots = as_shots(detect_cuts(video, shot_threshold), duration)
    coarse = [a for a, _ in detect_cuts(video, scene_threshold) if a > 0]
    return shots, group_scenes(shots, coarse, min_scene_sec=min_scene_sec)
