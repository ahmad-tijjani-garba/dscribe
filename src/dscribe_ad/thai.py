"""Thai script check (stage 7). VachanaTTS length measurement (stage 8) is added in M3.

A Thai line passes when it has Thai letters and nothing outside Thai script, spaces, digits and basic punctuation.
The check exists because models slip other scripts into Thai: in v0.5 tests Qwen3-32B wrote a Chinese character
(兜, from 兜帽 "hood") into a Thai sentence three times in a row.

`clean_thai` repairs mark order and doubled marks before any check: on Replicate (2026-11-26) Qwen3.8-27B wrote
"ท่ี" (tone mark before the vowel; should be "ที่") and "นั่่ง" (doubled tone mark). They look almost right on
screen but are different strings, which a voice may read wrongly. Misspelt words (เปลี่น for เปลี่ยน) cannot be
repaired this way.
"""

from __future__ import annotations

import re

_THAI_LETTER = re.compile(r"[ก-ฮ]")
_TONE = "่้๊๋"                                     # mai ek, tho, tri, chattawa
_VOWEL_MARK = "ัิีึืฺุู"         # vowel signs above / below the letter
_ALL_MARKS = _TONE + _VOWEL_MARK + "็์ํ๎"            # + maitaikhu, thanthakhat, nikhahit, yamakkan
_TONE_THEN_VOWEL = re.compile(f"([{_TONE}])([{_VOWEL_MARK}])")
_DOUBLED_MARK = re.compile(f"([{_ALL_MARKS}])\\1+")
_TWO_TONES = re.compile(f"([{_TONE}])[{_TONE}]+")
_ZERO_WIDTH = re.compile("[​‌‍⁠﻿]")
_ORPHAN_MARK = re.compile(f"(?:^|[^ก-ฮ{_ALL_MARKS}])[{_ALL_MARKS}]")
_ALLOWED = re.compile(r"[฀-๿\s0-9.,!?'\"()\-–:;…]")
POLITE_PARTICLES = ("ครับ", "ค่ะ", "คะ", "นะคะ", "นะครับ")


def clean_thai(text: str) -> str:
    """Thai line with marks in the standard order (consonant, vowel above/below, tone), doubled marks and
    zero-width characters removed, spaces collapsed. Changes nothing a reader would notice."""
    t = _ZERO_WIDTH.sub("", text or "")
    t = _TONE_THEN_VOWEL.sub(r"\2\1", t)
    t = _DOUBLED_MARK.sub(r"\1", t)
    t = _TWO_TONES.sub(r"\1", t)
    return " ".join(t.split())


def bad_chars(text: str) -> str:
    """Characters that are not allowed in a Thai line, in order of appearance, without repeats."""
    seen: list[str] = []
    for ch in text:
        if not _ALLOWED.match(ch) and ch not in seen:
            seen.append(ch)
    return "".join(seen)


def is_thai(text: str) -> bool:
    text = (text or "").strip()
    return bool(text) and bool(_THAI_LETTER.search(text)) and not bad_chars(text)


def script_problem(text: str) -> str | None:
    """Hard check: a line the Thai voice cannot read properly (empty, no Thai, other scripts), or None."""
    text = (text or "").strip()
    if not text:
        return "empty"
    if not _THAI_LETTER.search(text):
        return "no Thai letters"
    bad = bad_chars(text)
    if bad:
        return f"contains non-Thai characters: {bad}"
    if _ORPHAN_MARK.search(text):
        return "malformed Thai: a vowel or tone mark with no letter before it"
    return None


def problem(text: str) -> str | None:
    """Why a Thai AD line is not acceptable (script, or a polite particle), or None."""
    hard = script_problem(text)
    if hard:
        return hard
    if (text or "").strip().rstrip(".!?… ").endswith(POLITE_PARTICLES):
        return "ends with a polite particle (ครับ/ค่ะ), which AD does not use"
    return None
