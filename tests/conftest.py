from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "docs" / "contracts"


@pytest.fixture
def contracts_dir() -> Path:
    return CONTRACTS


def make_video(path: Path, colours: list[tuple[int, int, int]], seconds_each: float, fps: int = 10,
               size: tuple[int, int] = (160, 90)) -> Path:
    """A tiny synthetic MP4: one flat colour per shot, so every colour change is a hard cut."""
    import cv2
    import numpy as np

    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert w.isOpened(), "OpenCV cannot write mp4v here"
    for c in colours:
        frame = np.full((size[1], size[0], 3), c, dtype=np.uint8)
        for _ in range(int(seconds_each * fps)):
            w.write(frame)
    w.release()
    return path


# BGR shot colours that differ in brightness as well as hue: PySceneDetect's ContentDetector averages the hue,
# saturation and brightness changes, so two equally bright colours (e.g. red -> green) score only ~20, below 27.
RED, DARK_GREEN, LIGHT_GREY, DARK_RED = (0, 0, 200), (0, 60, 0), (220, 220, 220), (0, 0, 40)


@pytest.fixture
def video_6s(tmp_path) -> Path:
    """6 s, three 2-second shots (cuts at 2 s and 4 s)."""
    return make_video(tmp_path / "v.mp4", [RED, DARK_GREEN, LIGHT_GREY], 2.0)
