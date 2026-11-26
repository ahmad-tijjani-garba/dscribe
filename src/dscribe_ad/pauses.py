"""Stage 4: pauses in speech, from the transcript, and the slots narration may fill.

Narration may only go where nobody speaks. Pauses are the gaps between transcript segments (word times when given),
kept `margin_sec` clear of speech on each side. Pauses shorter than `min_pause_sec` are skipped and reported. Each
remaining pause is split at shot cuts, so a slot never starts before the shot it describes, and long pieces are split
at `max_slot_sec`. The first slot of a pause may describe what happened up to `lookback_sec` before it, under the
preceding dialogue. Adapted from avdesc (gaps.py, planner.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from .config import Settings
from .contracts import SegmentId, Shot, SkippedGap, Transcript

Interval = tuple[float, float]
MIN_REPORTED_GAP = 0.1   # gaps shorter than this between segments are not worth listing as skipped


@dataclass
class Gap:
    start: float                      # usable pause, after margins
    end: float
    raw: Interval                     # silence between the speech on either side
    before: Optional[SegmentId]       # transcript segment just before (None: start of video)
    after: Optional[SegmentId]        # transcript segment just after (None: end of video)

    @property
    def seconds(self) -> float:
        return self.end - self.start


@dataclass
class Slot:
    id: str
    start: float                      # narration may start here
    end: float                        # ...and must be finished by here
    window: Interval                  # visual content this slot may describe
    between_asr: tuple[Optional[SegmentId], Optional[SegmentId]]
    gap: int                          # index of the pause it belongs to
    cuts: list[float] = field(default_factory=list)      # shot changes inside the window
    shot_ids: list[int] = field(default_factory=list)    # shots the window overlaps

    @property
    def seconds(self) -> float:
        return self.end - self.start


@dataclass
class _Run:
    start: float
    end: float
    first: SegmentId
    last: SegmentId


def speech_runs(t: Transcript, duration: float, join_within: float = 0.0) -> list[_Run]:
    """Speech intervals in time order, overlapping (or nearly touching) segments merged into one run."""
    runs: list[_Run] = []
    for seg in sorted(t.segments, key=lambda s: s.speech()):
        a, b = seg.speech()
        a, b = min(a, duration), min(b, duration)
        if b <= a:
            continue
        if runs and a - runs[-1].end <= join_within:
            if b > runs[-1].end:
                runs[-1].end, runs[-1].last = b, seg.id
        else:
            runs.append(_Run(a, b, seg.id, seg.id))
    return runs


def find_gaps(t: Transcript, duration: float, s: Settings) -> tuple[list[Gap], list[SkippedGap]]:
    gaps: list[Gap] = []
    skipped: list[SkippedGap] = []

    def consider(raw0: float, raw1: float, before, after) -> None:
        if raw1 - raw0 <= 0:
            return
        use0 = raw0 if before is None else raw0 + s.margin_sec
        use1 = raw1 if after is None else raw1 - s.margin_sec
        if use1 - use0 >= s.min_pause_sec:
            gaps.append(Gap(round(use0, 3), round(use1, 3), (round(raw0, 3), round(raw1, 3)), before, after))
        elif raw1 - raw0 >= MIN_REPORTED_GAP:
            skipped.append(SkippedGap(start=round(raw0, 3), end=round(raw1, 3), reason="too_short"))

    cursor, prev = 0.0, None
    for run in speech_runs(t, duration, s.join_speech_sec):
        consider(cursor, run.start, prev, run.first)
        cursor, prev = max(cursor, run.end), run.last
    consider(cursor, duration, prev, None)
    return gaps, skipped


def _pieces(g0: float, g1: float, cut_times: list[float], s: Settings) -> list[Interval]:
    """Split a pause at every shot cut and drop pieces too short to narrate. A pause made only of very short shots
    (a montage) stays one piece. Long pieces are split at max_slot_sec."""
    bounds = [g0] + [c for c in cut_times if g0 < c < g1] + [g1]
    kept = [(a, b) for a, b in zip(bounds, bounds[1:]) if b - a >= s.min_pause_sec] or [(g0, g1)]
    out: list[Interval] = []
    for a, b in kept:
        n = max(1, math.ceil((b - a) / s.max_slot_sec))
        step = (b - a) / n
        out += [(a + i * step, a + (i + 1) * step) for i in range(n)]
    return out


def plan_slots(gaps: list[Gap], shots: list[Shot], s: Settings) -> list[Slot]:
    cut_times = sorted(sh.start for sh in shots if sh.start > 0)
    slots: list[Slot] = []
    for gi, g in enumerate(gaps):
        for i, (a, b) in enumerate(_pieces(g.start, g.end, cut_times, s)):
            if i:
                a += s.breath_sec
            if b - a < s.min_pause_sec:
                continue
            a, b = round(a, 3), round(b, 3)
            window = (round(max(0.0, a - s.lookback_sec), 3) if i == 0 else a, b)
            cuts = [c for c in cut_times if window[0] < c < window[1]]
            ids = [sh.id for sh in shots if sh.start < window[1] and sh.end > window[0]]
            slots.append(Slot("", a, b, window, (g.before, g.after), gi, cuts, ids))
    for k, sl in enumerate(slots, 1):
        sl.id = f"s{k:04d}"
    return slots
