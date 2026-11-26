"""Stages 9-10: choose which lines are read and when, with measured lengths, then confirm each one fits.

Stage 9, schedule: the WWH exact scheduler (Sterner et al. 2026; wwh_schedule.py, unchanged from avdesc) with
measured lengths. Every candidate offers its full and short wording, each at normal speed and at `max_speed`, both
lengths measured (speed-up shortens less than its factor, so it is never computed as length / speed); the
scheduler maximises importance x seconds with every line inside one pause, its middle within `wwh_delta_sec` of the
middle of what it describes, in order, never overlapping, and never the same wording twice in a row. `breath_sec` of
silence is reserved after each line. Then near-repeats are dropped: a line that mostly says again what a line
read shortly before it said (on Replicate, 2026-11-26, "ชื่อเรื่อง ซินเทล" was followed by "ชื่อเรื่อง ซินเทล
บนหน้าจอ"; WWH only blocks identical wording). Last, a density cap (lines per 60 s) drops the least important lines.

WWH counts words with an ASCII pattern, so Thai wordings are passed to it as stable tokens (a hash of the text);
identical Thai lines get identical tokens, which keeps the no-repeat rule working. Lengths always come measured.

Stage 10, fit check: each chosen line is synthesised at its chosen speed. If it would run past its limit (the end
of its pause, or the next line minus breath) it is tried at `max_speed`, and dropped if it still does not fit.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from .config import Settings
from .pauses import Gap, Slot
from .tts import Voice
from .writer import Candidate
from .wwh_schedule import Element, schedule

EPS = 1e-6


@dataclass
class Choice:
    slot_id: str
    text: str                 # the line read out (primary language)
    text_en: str
    importance: int
    variant: int              # 0 = full wording, 1 = short
    speed: float
    start: float
    seconds: float            # speaking time (planned, then measured at `speed` by the fit check)
    gap: int                  # index of its pause
    limit: float = 0.0        # latest end: end of its pause or the next line minus breath (set by fit)

    @property
    def end(self) -> float:
        return self.start + self.seconds


@dataclass
class ScheduleResult:
    choices: list[Choice] = field(default_factory=list)
    not_chosen: list[str] = field(default_factory=list)          # slot ids whose line the scheduler left out
    density_dropped: list[str] = field(default_factory=list)
    repeat_dropped: list[str] = field(default_factory=list)      # near-repeats of a line read shortly before
    fit: dict[str, int] = field(default_factory=lambda: {"fitted": 0, "shortened": 0, "sped_up": 0, "dropped": 0})
    does_not_fit: list[str] = field(default_factory=list)


def token(text: str) -> str:
    return "w" + hashlib.md5(" ".join(text.split()).encode("utf-8")).hexdigest()[:12]


class WordRate:
    """Length estimate for languages without a measured voice (English): words at `words_per_sec`."""
    name = "estimate"

    def __init__(self, words_per_sec: float = 2.5):
        self.wps = words_per_sec

    def seconds(self, text: str, speed: float = 1.0) -> float:
        return round(max(1, len(text.split())) / self.wps / speed, 3)


def _gap_of(start: float, end: float, gaps: list[Gap]) -> int:
    for i, g in enumerate(gaps):
        if g.start - EPS <= start and end <= g.end + EPS:
            return i
    return -1


def schedule_lines(cands: dict[str, Candidate], slots: list[Slot], gaps: list[Gap], voice: Voice, s: Settings,
                   primary: str = "th") -> ScheduleResult:
    res = ScheduleResult()
    by_id = {sl.id: sl for sl in slots}
    order = sorted((c for c in cands.values() if c.slot_id in by_id), key=lambda c: by_id[c.slot_id].start)
    speeds = (1.0, s.max_speed) if s.max_speed > 1.0 + EPS else (1.0,)
    els, info = [], []
    for c in order:
        texts = c.th if primary == "th" else c.en
        variants, durs, meta = [], [], []
        for k, text in enumerate(texts):
            for sp in speeds:
                # measured at each speed: VachanaTTS at 1.15x is only ~6% shorter, not 1/1.15 (LANTA, 2026-11-26)
                secs = voice.seconds(text, sp)
                variants.append(token(text))
                durs.append(secs + s.breath_sec)
                meta.append((k, sp, round(secs, 3)))
        els.append(Element(c.slot_id, variants, by_id[c.slot_id].window, c.importance / 3.0, durs))
        info.append((c, texts, meta))
    placed, _ = schedule(els, [(g.start, g.end) for g in gaps], delta=s.wwh_delta_sec, no_repeat=True,
                         centre_on_event=s.wwh_centre)
    chosen_ids = set()
    for p in placed:
        c, texts, meta = info[p.element]
        k, sp, secs = meta[p.variant]
        en = c.en[min(k, len(c.en) - 1)] if c.en else ""
        res.choices.append(Choice(c.slot_id, texts[k], en, c.importance, k, sp, round(p.start, 3), secs,
                                  _gap_of(p.start, p.start + secs, gaps)))
        chosen_ids.add(c.slot_id)
    res.not_chosen = [c.slot_id for c in order if c.slot_id not in chosen_ids]
    _drop_repeats(res, s)
    _density_cap(res, s)
    return res


def _bigrams(text: str) -> set[str]:
    t = "".join(text.split())
    return {t[i:i + 2] for i in range(len(t) - 1)} or ({t} if t else set())


def near_repeat(a: str, b: str, threshold: float) -> bool:
    """True when most of the shorter line's character pairs also occur in the other line (works for Thai, which
    has no spaces between words)."""
    x, y = _bigrams(a), _bigrams(b)
    small = min(len(x), len(y))
    return small > 0 and len(x & y) / small >= threshold


def _drop_repeats(res: ScheduleResult, s: Settings) -> None:
    """Drop a line that repeats a line read up to `repeat_window_sec` before it; of the two, the more important one
    stays (the earlier one on a tie)."""
    if s.repeat_similarity <= 0:
        return
    kept: list[Choice] = []
    for c in sorted(res.choices, key=lambda x: x.start):
        twin = next((k for k in reversed(kept) if c.start - (k.start + k.seconds) <= s.repeat_window_sec
                     and near_repeat(k.text, c.text, s.repeat_similarity)), None)
        if twin is None:
            kept.append(c)
        elif c.importance > twin.importance:
            kept[kept.index(twin)] = c
            res.repeat_dropped.append(twin.slot_id)
        else:
            res.repeat_dropped.append(c.slot_id)
    res.choices = sorted(kept, key=lambda x: x.start)


def _density_cap(res: ScheduleResult, s: Settings) -> None:
    cap = s.lines_per_min()
    if cap <= 0:
        return
    while True:
        res.choices.sort(key=lambda c: c.start)
        worst = None
        for i, c in enumerate(res.choices):
            window = [x for x in res.choices[i:] if x.start < c.start + 60.0]
            if len(window) > cap:
                worst = min(window, key=lambda x: (x.importance, x.seconds))
                break
        if worst is None:
            return
        res.choices.remove(worst)
        res.density_dropped.append(worst.slot_id)


def fit_check(res: ScheduleResult, gaps: list[Gap], voice: Voice, s: Settings) -> ScheduleResult:
    res.choices.sort(key=lambda c: c.start)
    kept: list[Choice] = []
    for i, c in enumerate(res.choices):
        gap_end = gaps[c.gap].end if 0 <= c.gap < len(gaps) else c.end
        nxt = res.choices[i + 1].start - s.breath_sec if i + 1 < len(res.choices) else float("inf")
        c.limit = round(min(gap_end, nxt), 3)
        real = voice.seconds(c.text, c.speed)
        if c.start + real > c.limit + s.fit_tolerance_sec and c.speed < s.max_speed - EPS:
            c.speed = s.max_speed
            real = voice.seconds(c.text, c.speed)
        if c.start + real > c.limit + s.fit_tolerance_sec:
            res.does_not_fit.append(c.slot_id)
            res.fit["dropped"] += 1
            continue
        c.seconds = round(real, 3)
        # within the tolerance a line may end up to fit_tolerance_sec past its limit: that comes out of the
        # 0.25 s margin before speech, never out of speech itself; report the true length and limit
        c.limit = max(c.limit, round(c.start + c.seconds, 3))
        kept.append(c)
        res.fit["fitted"] += 1
        res.fit["shortened"] += c.variant > 0
        res.fit["sped_up"] += c.speed > 1.0 + EPS
    res.choices = kept
    return res
