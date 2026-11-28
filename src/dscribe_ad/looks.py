"""Stage 6b, looks: what each known character looks like, seen in the frames when their name is spoken.

Why (Thai drama pilot, 2026-11-28): the writer has to decide who on screen a name belongs to. With story notes in the
cast list it often got it right but the notes gave the plot away; without them it put names on the wrong people (the
hero narrated doing the culprit's actions) or, told to be careful, named almost nobody. A look ("เด็กชายสวมหมวกแก๊ป
สีแดง") is the clue the writer needs, and it carries no plot.

How: for each known name (up to `looks_max_names`), the moments it is spoken (up to `looks_moments`, spread over the
programme) give frames at a quarter and three quarters of each line; one grid per name. The vision model gets, per
name, the grid and the lines spoken, and says who in the frames has that name (the speaker, the person spoken to, or
someone talked about), how sure it is, and the look in Thai (boy / girl / man / woman, age, clothing, hair). Only
"high" and "medium" answers are kept; the plot filter of the cast notes applies to looks too. `looks_per_call` names
per call, calls in parallel.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from . import media
from .cast import clean_note, mmss, name_of, nospace
from .config import Settings
from .contracts import Transcript
from .llm import LLMClient, LLMError, Usage

log = logging.getLogger("dscribe_ad.looks")

LOOKS_SYSTEM = """You match character names to how they look. For each NAME you get one image: a grid of numbered \
frames taken while the dialogue lines given for that name are spoken. The name may belong to the speaker, to the \
person spoken to, or to someone talked about who is on screen. Say who in the frames has that NAME:
- "look": a short visual identity in Thai that makes the person easy to recognise later: boy, girl, man or woman \
(เด็กชาย, เด็กหญิง, ชาย, หญิง) and age group, clothing, hair, glasses or other things that stand out \
(e.g. "เด็กชายสวมหมวกแก๊ปสีแดง", "ชายวัยกลางคน ไว้หนวด ผูกเนกไท");
- "sure": "high", "medium" or "low".
If you cannot tell which person it is, "sure" is "low" and "look" is empty. Use only the frames and the lines, never \
what the person does in the story. Return JSON only: {"people": [{"name": "...", "look": "...", "sure": "..."}]}."""

LOOKS_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["people"],
    "properties": {"people": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["name", "look", "sure"],
        "properties": {"name": {"type": "string"}, "look": {"type": "string"},
                       "sure": {"type": "string", "enum": ["high", "medium", "low"]}}}}},
}


def moments(t: Transcript, name: str, k: int) -> list:
    """Up to k transcript segments in which `name` is spoken, spread over the programme (first, last, between)."""
    n = nospace(name)
    hits = [seg for seg in t.segments if n and seg.text and n in nospace(seg.text)]
    if len(hits) <= k:
        return hits
    picks = sorted({round(i * (len(hits) - 1) / (k - 1)) for i in range(k)}) if k > 1 else [0]
    return [hits[i] for i in picks]


def _grid(video: Path, segs: list, out: Path, s: Settings) -> Optional[Path]:
    times = []
    for seg in segs:
        d = max(0.0, seg.end - seg.start)
        times += [seg.start + 0.25 * d, seg.start + 0.75 * d]
    frames = media.extract_frames(video, times, s.frame_max_side)
    return media.make_grid(frames, out) if frames else None


def name_looks(t: Transcript, known: list[str], video: Path, s: Settings, llm: LLMClient,
               workdir: Path) -> tuple[dict[str, str], Usage, list[str]]:
    """{name: look} for the known names whose look the model is sure of (high / medium)."""
    usage, errors = Usage(), []
    items = []                                              # (name, grid, lines)
    for i, entry in enumerate(known[: s.looks_max_names]):
        name = name_of(entry)
        segs = moments(t, name, s.looks_moments)
        if not name or not segs:
            continue
        try:
            grid = _grid(video, segs, workdir / "looks" / f"{i + 1:02d}.jpg", s)
        except (RuntimeError, ValueError, OSError) as e:
            errors.append(f"looks: frames for {name}: {e}")
            continue
        if grid is not None:
            items.append((name, grid, [f"[{mmss(seg.start)}] {' '.join(seg.text.split())[:80]}" for seg in segs]))
    batches = [items[i:i + s.looks_per_call] for i in range(0, len(items), max(1, s.looks_per_call))]

    def ask(batch):
        text = "\n".join(f"NAME {k}: {n} | image {k} | lines: " + " / ".join(lines)
                         for k, (n, _, lines) in enumerate(batch, 1))
        try:
            return llm.chat_json(LOOKS_SYSTEM, text, [g for _, g, _ in batch], LOOKS_SCHEMA, "looks"), None
        except LLMError as e:
            return None, e

    looks: dict[str, str] = {}
    if not batches:
        return looks, usage, errors
    with ThreadPoolExecutor(max_workers=min(len(batches), max(1, s.write_parallel))) as pool:
        answers = list(pool.map(ask, batches))
    for batch, (got, err) in zip(batches, answers):
        if err is not None:
            errors.append(f"looks: {err}")
            continue
        reply, u = got
        usage.add(u)
        asked = {nospace(n): n for n, _, _ in batch}
        for p in reply.get("people") or []:
            if not isinstance(p, dict) or p.get("sure") not in ("high", "medium"):
                continue
            name = asked.get(nospace(str(p.get("name") or "")))
            look = clean_note(str(p.get("look") or ""))
            if name and look:
                looks[name] = look
    return looks, usage, errors


def with_looks(known: list[str], looks: dict[str, str]) -> list[str]:
    """Known-name entries with "; looks: ..." added where a look was found."""
    out = []
    for entry in known:
        look = looks.get(name_of(entry))
        if not look:
            out.append(entry)
        else:
            out.append(f"{entry}; looks: {look}" if " — " in entry else f"{entry} — looks: {look}")
    return out
