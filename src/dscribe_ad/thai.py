"""Thai script check (stage 7). VachanaTTS length measurement (stage 8) is added in M3.

A Thai line passes when it has Thai letters and nothing outside Thai script, spaces, digits and basic punctuation.
The check exists because models slip other scripts into Thai: in v0.5 tests Qwen3-32B wrote a Chinese character
(兜, from 兜帽 "hood") into a Thai sentence three times in a row.
"""

from __future__ import annotations

import re

_THAI_LETTER = re.compile(r"[ก-ฮ]")
_ALLOWED = re.compile(r"[฀-๿\s0-9.,!?'\"()\-–:;…]")
POLITE_PARTICLES = ("ครับ", "ค่ะ", "คะ", "นะคะ", "นะครับ")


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
    return None


def problem(text: str) -> str | None:
    """Why a Thai AD line is not acceptable (script, or a polite particle), or None."""
    hard = script_problem(text)
    if hard:
        return hard
    if (text or "").strip().rstrip(".!?… ").endswith(POLITE_PARTICLES):
        return "ends with a polite particle (ครับ/ค่ะ), which AD does not use"
    return None
