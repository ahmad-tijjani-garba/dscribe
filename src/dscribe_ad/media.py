"""Stages 2 and 5: probe the video, pick frame times, extract frames and tile them into one grid per slot.

OpenCV only, no ffmpeg binary. Adapted from avdesc (media.py, planner.frame_times).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

Interval = tuple[float, float]


@dataclass(frozen=True)
class VideoInfo:
    duration: float
    fps: float
    width: int
    height: int


def probe(path: str | Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {Path(path).name}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    return VideoInfo(round(frames / fps, 3) if fps else 0.0, round(fps, 3), width, height)


def frame_times(window: Interval, shots: list[Interval], n: int) -> list[float]:
    """Spread n frames so every shot in the window is seen (newest shots first when there are more shots than
    frames)."""
    ws, we = window
    parts = [(max(a, ws), min(b, we)) for a, b in shots if min(b, we) - max(a, ws) > 0.04] or [(ws, we)]
    if len(parts) > n:
        parts = parts[-n:]
    counts = [1] * len(parts)
    for _ in range(n - len(parts)):  # extra frames go to the longest part per frame
        k = max(range(len(parts)), key=lambda i: (parts[i][1] - parts[i][0]) / (counts[i] + 1))
        counts[k] += 1
    times: list[float] = []
    for (a, b), c in zip(parts, counts):
        times += [round(a + (b - a) * (j + 1) / (c + 1), 3) for j in range(c)]
    return sorted(times)


def _resize(frame: np.ndarray, max_side: int) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return frame
    return cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def extract_frames(video: str | Path, times: list[float], max_side: int = 512) -> list[np.ndarray]:
    """One frame per timestamp (frames that cannot be read are left out)."""
    out: list[np.ndarray] = []
    cap = cv2.VideoCapture(str(video))
    try:
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            if ok:
                out.append(_resize(frame, max_side))
    finally:
        cap.release()
    return out


def make_grid(frames: list[np.ndarray], out_path: Path) -> Path:
    """Tile frames into one JPEG (numbered 1..n, row-major), with the column count that makes it closest to square."""
    if not frames:
        raise ValueError("no frames to tile")
    h, w = frames[0].shape[:2]
    imgs = [cv2.resize(im, (w, h)) if im.shape[:2] != (h, w) else im for im in frames]
    n = len(imgs)
    cols = min(range(1, n + 1), key=lambda c: abs((c * w) / (-(-n // c) * h) - 1))
    rows = -(-n // cols)
    canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        tile = im.copy()
        cv2.rectangle(tile, (0, 0), (34, 30), (0, 0, 0), -1)
        cv2.putText(tile, str(i + 1), (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = tile
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85]):
        raise RuntimeError(f"could not write {out_path.name}")
    return out_path
