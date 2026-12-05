"""Stages 6-7: write candidate AD lines for the slots, then check the Thai.

One step per pause (decided by the one-model test): the model sees one frame grid per slot and writes directly, in
batches of `slots_per_call` slots. For each slot it returns a full and a short wording in Thai and in English, and an
importance 0-3 (0 = nothing worth saying). The scheduler (M3) later picks which lines are read, using lengths measured
with the Thai voice.

Thai lines that fail the script check are sent back (text only, cheaper) with the reason, up to `thai_retries`
times; a line that still fails is dropped and counted. Adapted from avdesc (describe/base.py) and avdesc v0.5 thai.py.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .cast import NameCheck, heard_near, name_of
from .config import Settings
from .contracts import Transcript
from .llm import LLMClient, LLMError, Usage
from .pauses import Slot
from .rules import NBTC_RULES, english_flags, leaks, rule_name, style_problems
from .thai import clean_thai, script_problem

log = logging.getLogger("dscribe_ad.writer")

DENSITY = {
    "sparse": "Be very selective: roughly 2-3 lines per minute, only what the story cannot do without.",
    "standard": "Typically 6-10 lines per minute, most of them where nobody speaks for a while; give routine actions "
                "importance 1.",
    "dense": "Fill most slots when there is something useful to say (e.g. silent or very visual content).",
}

WRITER_SYSTEM = """You are a professional audio describer writing audio description (AD) for blind and \
low-vision viewers. The main language is Thai; you also give the same content in English.

You receive a TIMELINE of DIALOGUE lines (what the audience hears) and SLOTS (pauses in the dialogue where \
narration can go). Each slot refers to one attached image ("image N"): a grid of frames from the slot's window, numbered in time \
order left to right, then top to bottom. Every image comes right after its label "image N = SLOT <id>", so you \
never need to count images. A slot's window may begin a few seconds before the pause, under the dialogue.

For EVERY slot listed, return one entry:
- importance: 3 = the story cannot be followed without it (new place or time, a character enters or leaves, a \
plot-changing action, important on-screen text); 2 = a useful reaction or detail; 1 = routine; 0 = nothing new \
worth saying (then leave the four texts empty).
- th_full / en_full: the description; th_short / en_short: the same content, about half as long. Each slot gives \
a length limit; stay within it. A slot of 3 s or more also gives a target: there, th_full should reach the target, \
as professional describers do in a long pause: who, what they do and how (two or three related actions or \
details, in one or two sentences), never padding or guessing. A shorter slot gets a short phrase.

Rules:
1. Describe only what the image shows. Never invent, never anticipate events after the pause. If unsure, be general. \
Each slot's entry describes its own image (the one labelled with its slot id), never a neighbouring slot's: \
neighbouring slots often look alike, so check the label.
2. Do not repeat what the dialogue already makes clear or what an earlier line said; describe what changed.
3. Present tense, third person, short and concrete, active verbs, most important information first. Describe the \
action, not the picture: never "we see", "the image", "frame", "camera", "grid". People never look or smile \
"at the camera": they look straight ahead (มองตรงมาข้างหน้า).
4. On-screen text: Thai text and numbers exactly as written. Foreign text in the Thai lines: translate ordinary words into Thai and write only names, brands and titles in Thai letters (see the NBTC foreign-text rule). In the English lines, quote English text as written. For credits, only the main information.
5. People and animals: use a name only from the KNOWN NAMES (spoken in the dialogue, or given), spelt as given \
there, or a name written on screen for that character; never make up a name or nickname, and never use one listed \
as not a name. Names marked "(given)" are correct: prefer them; a name heard in the dialogue that may be the same \
person is probably a mishearing of the given one. The notes after a name are for you: never tell the story ahead of \
what the image shows. Give a known name to someone only when the dialogue or the screen makes clear who it is (they \
are called by it and answer, or a caption names them); otherwise a brief, consistent visual description ("the \
woman in the yellow raincoat"). Names in cast captions and credits (after "แสดงโดย", \
"นำแสดงโดย", "starring", or in a list of cast) are ACTORS, not characters: you may read them as on-screen text \
("... แสดงโดย <actor>"), but never use an actor's name for the character, in a line or in the character list.
6. Thai: natural spoken Thai as a professional Thai describer would say it. Thai script only: no Chinese \
characters, no English words (write names and loanwords in Thai script, the usual way). No polite particles \
(ครับ, ค่ะ). Spell each name the same way every time.
7. Keep the character list: one "Name: visual identity" entry per character whose name you use (character \
names only, never actors' names); keep earlier entries.
8. A slot marked "new scene" starts a new scene: describe the new place (and time, if it changed) first. "new \
scene" is a note for you: never write it, nor any scene label (no "ฉากใหม่", "ฉากเปลี่ยน", "ฉากเปิดเรื่อง"): just say \
where and when the story now is.
{density}

Follow the Thai broadcasting regulator's audio-description standard (NBTC, กสทช.):
{nbtc}

Return JSON only: {{"lines": [...], "characters": [...]}}."""

FIX_SYSTEM = """You correct Thai audio-description lines to follow the NBTC (กสทช.) standard. Thai script only (no \
Chinese characters, no English words; write names and loanwords in Thai script); no polite particles (ครับ, ค่ะ); \
semi-formal spoken Thai; plain present tense without "กำลัง"; never "เห็น", "ภาพ" or "ปรากฏ" (describe the action \
directly, or say "หน้าจอ"); no filmmaking terms; never "ฉากใหม่"; left/right instead of compass directions; common \
colours only; sizes as whole numbers. A name that is not known: use a short visual description of the person. Keep the meaning of the English and do not make the line longer. Return JSON only: \
{"lines": [...]}."""

_TEXT = {"type": "string"}
REPLY_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["lines", "characters"],
    "properties": {
        "lines": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["slot_id", "importance", "th_full", "th_short", "en_full", "en_short"],
            "properties": {"slot_id": _TEXT, "importance": {"type": "integer", "enum": [0, 1, 2, 3]},
                           "th_full": _TEXT, "th_short": _TEXT, "en_full": _TEXT, "en_short": _TEXT}}},
        "characters": {"type": "array", "items": _TEXT},
    },
}
FIX_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["lines"],
    "properties": {"lines": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["slot_id", "th_full", "th_short"],
        "properties": {"slot_id": _TEXT, "th_full": _TEXT, "th_short": _TEXT}}}},
}


@dataclass
class Candidate:
    slot_id: str
    importance: int
    th: list[str]            # wordings, longest first (full, short); one entry if both are the same
    en: list[str]


@dataclass
class WriteResult:
    candidates: dict[str, Candidate] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)          # slot id -> no_line | thai_check_failed | model_error
    thai_check: dict[str, int] = field(default_factory=lambda: {"passed": 0, "retried": 0, "failed": 0})
    usage: Usage = field(default_factory=Usage)
    errors: list[str] = field(default_factory=list)
    characters: list[str] = field(default_factory=list)
    names: dict = field(default_factory=lambda: {"known": [], "rejected": {}})    # cast pass / name check
    # NBTC style checks (rules.style_problems): lines checked, clean at once, fixed by a retry, kept with flags
    # trimmed: a wording that still talked about the video was removed and the clean one kept; dropped: no clean
    # wording was left, so the line is not read
    nbtc: dict = field(default_factory=lambda: {"checked": 0, "clean": 0, "fixed": 0, "flagged": 0, "trimmed": 0,
                                                "dropped": 0, "flags": {}, "english_flags": {}})


def line_problems(th: list[str], names: Optional[NameCheck] = None) -> tuple[list[str], list[str]]:
    """(hard, style) problems of a candidate's Thai wordings, each as "'wording': reason". With `names`, a rejected
    (made-up) name in a wording is a style problem."""
    hard = [f"'{t}': {p}" for t in th if (p := script_problem(t))]
    style = [f"'{t}': {p}" for t in th for p in style_problems(t)]
    if names is not None:
        style += [f"'{t}': uses the name \"{n}\", which is not heard in the dialogue nor given: describe the person "
                  f"instead" for t in th for n in names.in_line(t)]
    return hard, style


def _variants(full: str, short: str) -> list[str]:
    full, short = (full or "").strip(), (short or "").strip()
    out = [t for t in (full, short) if t]
    return out[:1] if len(out) == 2 and out[0] == out[1] else out


def _thai_variants(full: str, short: str) -> list[str]:
    """Thai full and short wording after clean_thai (mark order, doubled marks)."""
    return _variants(clean_thai(full or ""), clean_thai(short or ""))


def budget(seconds: float, s: Settings) -> tuple[int, int]:
    """Rough limits for the model: Thai characters and English words that fit `seconds` (real lengths are measured)."""
    return max(6, int(seconds * s.thai_chars_per_sec)), max(2, int(seconds * s.en_words_per_sec))


def target(seconds: float, s: Settings) -> int:
    """Thai characters th_full should reach in a slot of `seconds` (0 = no target: short slots get a short phrase)."""
    if seconds < s.fill_from_sec or s.fill_share <= 0:
        return 0
    return int(budget(seconds, s)[0] * s.fill_share)


def batch_prompt(batch: list[Slot], images: dict[str, int], transcript: Transcript, s: Settings,
                 characters: list[str], previous: list[str], scene_starts: Optional[list[float]] = None,
                 known: Optional[list[str]] = None, rejected: Optional[list[str]] = None) -> str:
    lines = [f"Dialogue language: {transcript.language}."]
    if known:
        lines.append("KNOWN NAMES (from the whole dialogue, or given; spelt this way): " + "; ".join(known))
        near = heard_near(transcript, known, batch[0].window[0] - s.names_near_sec,
                          batch[-1].end + s.names_near_sec) if s.names_near_sec > 0 else []
        if near:
            lines.append(f"NAMES HEARD NEARBY (within {s.names_near_sec:.0f} s of these slots): " + "; ".join(near))
    if rejected:
        lines.append("Not names in this programme, never use: " + ", ".join(rejected))
    if characters:
        lines.append("Characters so far: " + "; ".join(characters))
    if previous:
        lines.append("Lines already written, most recent last: " + " | ".join(previous))
    t0 = max(0.0, batch[0].window[0] - 10.0)
    t1 = batch[-1].end
    events: list[tuple[float, str]] = []
    for seg in transcript.segments:
        if seg.end > t0 and seg.start < t1 and seg.text.strip():
            who = f" [{seg.speaker}]" if seg.speaker else ""
            events.append((seg.start, f"DIALOGUE {seg.start:.1f}-{seg.end:.1f}{who}: {seg.text.strip()}"))
    for sl in batch:
        th_chars, en_words = budget(sl.seconds, s)
        aim = target(sl.seconds, s)
        th_aim = f"th_full about {aim}, " if aim else "th_full "
        img = f"image {images[sl.id]}" if sl.id in images else "no image"
        cuts = f" | shot changes at {', '.join(f'{c:.1f}' for c in sl.cuts)}" if sl.cuts else ""
        scene = " | new scene" if any(sl.window[0] - 1e-6 <= t <= sl.end for t in scene_starts or []) else ""
        events.append((sl.start, f"SLOT {sl.id} | pause {sl.start:.1f}-{sl.end:.1f} ({sl.seconds:.1f} s) | {img} | "
                                 f"window from {sl.window[0]:.1f}{cuts}{scene} | {th_aim}at most {th_chars} Thai "
                                 f"characters, en_full at most {en_words} words"))
    events.sort(key=lambda e: e[0])
    lines.append("TIMELINE (seconds):")
    lines += [e[1] for e in events]
    lines.append(f"Write one entry for each of these slots: {', '.join(sl.id for sl in batch)}.")
    return "\n".join(lines)


def system_prompt(s: Settings) -> str:
    nbtc = "\n".join(f"- {r}" for r in NBTC_RULES)
    return WRITER_SYSTEM.format(density=DENSITY.get(s.density, DENSITY["standard"]), nbtc=nbtc)


def write(slots: list[Slot], grids: dict[str, Path], transcript: Transcript, s: Settings, llm: LLMClient,
          text_llm: Optional[LLMClient] = None, scene_starts: Optional[list[float]] = None,
          known_names: Optional[list[str]] = None) -> WriteResult:
    """Batches of `slots_per_call` slots, `write_parallel` calls at a time (a wave). Each wave's prompts carry the
    known names, the names rejected so far, the character list and the last lines of the waves before it; replies are
    then taken in slot order, so the result does not depend on which call answers first."""
    res = WriteResult()
    text_llm = text_llm or llm
    want_thai = "th" in s.narration_languages(transcript.language)
    system = system_prompt(s)
    known = list(known_names or [])
    names = NameCheck(transcript, known)
    res.names["known"] = known
    previous: list[str] = []
    queue = [slots[i:i + s.slots_per_call] for i in range(0, len(slots), s.slots_per_call)]
    while queue:
        wave = [queue.pop(0) for _ in range(min(max(1, s.write_parallel), len(queue)))]
        jobs = []
        for batch in wave:
            with_img = [sl for sl in batch if sl.id in grids]
            images = {sl.id: k for k, sl in enumerate(with_img, 1)}
            prompt = batch_prompt(batch, images, transcript, s, res.characters, previous[-4:], scene_starts, known,
                                  sorted(names.rejected))
            # each grid right after its label (2026-12-04: with 15 unlabelled grids in a row, lines sometimes
            # described a neighbouring slot's picture, in long pauses where the slots look alike)
            jobs.append((prompt, [(f"image {images[sl.id]} = SLOT {sl.id} (pause {sl.start:.1f}-{sl.end:.1f} s)",
                                   grids[sl.id]) for sl in with_img]))

        def ask(job):
            try:
                return llm.chat_json(system, job[0], job[1], REPLY_SCHEMA, "ad_lines"), None
            except LLMError as e:
                return None, e

        if len(jobs) == 1:
            answers = [ask(jobs[0])]
        else:
            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                answers = list(pool.map(ask, jobs))
        again: list[list[Slot]] = []
        for batch, (got, err) in zip(wave, answers):
            if err is not None:
                if err.truncated and len(batch) > 1:    # too much for one reply: split the batch and try again
                    half = len(batch) // 2
                    again += [batch[:half], batch[half:]]
                    continue
                res.errors.append(f"slots {batch[0].id}-{batch[-1].id}: {err}")
                for sl in batch:
                    res.skipped[sl.id] = "model_error"
                continue
            reply, u = got
            res.usage.add(u)
            _take(batch, reply, res, want_thai, text_llm, s, names)
            previous += [(c.th or c.en)[0] for sl in batch if (c := res.candidates.get(sl.id))]
        queue[:0] = again
    res.names["rejected"] = dict(names.rejected)
    return res


def _take(batch: list[Slot], reply: dict, res: WriteResult, want_thai: bool, text_llm: LLMClient, s: Settings,
          names: NameCheck) -> None:
    """One batch's reply: names checked first (a made-up one is rejected), then each line checked and fixed."""
    for c in characters_from(reply):
        n = name_of(c)
        if n and not names.ok(n):
            names.reject(n)
            continue
        if c not in res.characters:
            res.characters.append(c)
    res.characters = res.characters[-30:]
    by_id: dict[str, dict] = {}
    for line in reply.get("lines") or []:
        if isinstance(line, dict) and line.get("slot_id") not in by_id:
            by_id[str(line.get("slot_id"))] = line
    need_fix: dict[str, Candidate] = {}
    had_hard: set[str] = set()
    for sl in batch:
        line = by_id.get(sl.id)
        imp = int(line.get("importance") or 0) if line else 0
        th, en = (_thai_variants(line.get("th_full"), line.get("th_short")),
                  _variants(line.get("en_full"), line.get("en_short"))) if line else ([], [])
        if not line or imp <= 0 or not (th if want_thai else en):
            res.skipped[sl.id] = "no_line"
            continue
        cand = Candidate(sl.id, min(imp, 3), th, en)
        for t in en:
            for f in english_flags(t):
                res.nbtc["english_flags"][f] = res.nbtc["english_flags"].get(f, 0) + 1
        if not want_thai:
            res.candidates[sl.id] = cand
            continue
        hard, style = line_problems(th, names)
        res.nbtc["checked"] += 1
        if hard or style:
            need_fix[sl.id] = cand
            if hard:
                had_hard.add(sl.id)
        else:
            res.candidates[sl.id] = cand
            res.thai_check["passed"] += 1
            res.nbtc["clean"] += 1
    if need_fix:
        _fix_thai(need_fix, had_hard, res, text_llm, s, names)


def characters_from(reply: dict) -> list[str]:
    return [c.strip() for c in reply.get("characters") or [] if isinstance(c, str) and c.strip()]


def _accept(sid: str, c: Candidate, had_hard: set[str], res: WriteResult) -> None:
    res.candidates[sid] = c
    res.thai_check["retried" if sid in had_hard else "passed"] += 1


def _fix_thai(todo: dict[str, Candidate], had_hard: set[str], res: WriteResult, llm: LLMClient, s: Settings,
              names: Optional[NameCheck] = None) -> None:
    """Send lines with problems back (text only) up to thai_retries times. Afterwards a line that still has a script
    problem is dropped; a wording that still talks about the video (filmmaking term, scene label) is removed, and
    the line is dropped if no clean wording is left; other NBTC style problems are kept and their flags counted."""
    for _ in range(s.thai_retries):
        if not todo:
            break
        items = []
        for sid, c in todo.items():
            hard, style = line_problems(c.th, names)
            why = "; ".join(hard + style) or "fix it"
            items.append(f"{sid} | English: {' / '.join(c.en)} | Thai to fix: {' / '.join(c.th)} | problem: {why}")
        prompt = ("Rewrite th_full and th_short for these lines. Fix the problems named; keep everything else.\n"
                  + "\n".join(items))
        try:
            reply, u = llm.chat_json(FIX_SYSTEM, prompt, None, FIX_SCHEMA, "thai_fix")
            res.usage.add(u)
        except LLMError as e:
            res.errors.append(f"Thai fix: {e}")
            break
        for line in reply.get("lines") or []:
            sid = str(line.get("slot_id")) if isinstance(line, dict) else ""
            if sid in todo:
                th = _thai_variants(line.get("th_full"), line.get("th_short"))
                if th:
                    todo[sid].th = th
        for sid in [k for k, c in todo.items() if line_problems(c.th, names) == ([], [])]:
            _accept(sid, todo.pop(sid), had_hard, res)
            res.nbtc["fixed"] += 1
    for sid, c in todo.items():
        hard, style = line_problems(c.th, names)
        if hard:
            res.skipped[sid] = "thai_check_failed"
            res.thai_check["failed"] += 1
            continue
        keep = [k for k, t in enumerate(c.th) if not leaks(t)]
        if len(keep) < len(c.th):
            if not keep:
                res.skipped[sid] = "thai_check_failed"         # a failed check; the output contract keeps its reasons
                res.nbtc["dropped"] += 1
                continue
            if len(c.en) == len(c.th):                     # keep the English wordings paired with the Thai ones
                c.en = [c.en[k] for k in keep]
            c.th = [c.th[k] for k in keep]
            res.nbtc["trimmed"] += 1
            hard, style = line_problems(c.th, names)
            if not style:
                _accept(sid, c, had_hard, res)
                continue
        _accept(sid, c, had_hard, res)
        res.nbtc["flagged"] += 1
        for msg in style:
            key = rule_name(msg.split("': ", 1)[-1])
            res.nbtc["flags"][key] = res.nbtc["flags"].get(key, 0) + 1
