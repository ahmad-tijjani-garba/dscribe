"""Stage 6a, names: which character names are really spoken in the programme, and the check against invented ones.

In the Thai drama pilot (2026-11-28) the writer saw only ~10 s of dialogue around each pause, so it missed names said
elsewhere (the dog "มอม", named 19 times, was never named) and made others up (จิ๋ม, มุก, ป๊ะป๋า: in neither the
dialogue nor the professional AD). So, before writing:

- the cast pass: one text-only call reads the whole transcript and lists the names spoken in it, with what the
  dialogue tells about who each one is; a name is kept only if it really occurs in the transcript;
- names given by the producer (the `names` setting, "name: description; ...") are always kept, first;
- while writing, a Thai name in the model's character list that is neither known nor in the transcript is rejected:
  lines using it are sent back to be rewritten with a description, and later batches are told not to use it.

Limits: a name shown only on screen (a caption that is not also spoken) is rejected too, unless given in `names`;
generic labels ("เด็กชายหมวกแดง", "ครูผู้หญิง") and names not in Thai script are not checked.
"""

from __future__ import annotations

import re
from typing import Optional

from .config import Settings
from .contracts import Transcript
from .llm import LLMClient, Usage

CAST_SYSTEM = """You read the dialogue transcript of one programme. It comes from automatic speech recognition, so \
some words are misheard. List the names and nicknames of the CHARACTERS (people or animals in the story) that are \
spoken in it, written as in the transcript (its most frequent spelling), and for each one what the dialogue tells \
about who it is: role, relation to others, who calls them by that name. Leave out real people outside the story \
(presenters, the author, sponsors), places, and ordinary words. At most 30, the most important first. \
Return JSON only: {"names": [{"name": "...", "who": "..."}]}."""

CAST_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["names"],
    "properties": {"names": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["name", "who"],
        "properties": {"name": {"type": "string"}, "who": {"type": "string"}}}}},
}

# titles before a name ("ครูสมาน", "รองดำรง", "ป้าพร"): the name itself is what follows
HONORIFICS = ("นางสาว", "เด็กชาย", "เด็กหญิง", "อาจารย์", "หม่อม", "คุณ", "ครู", "รอง", "ผอ.", "ผอ", "ป้า", "ลุง", "น้า",
              "อา", "พี่", "น้อง", "ยาย", "ตา", "นาย", "นาง", "ด.ช.", "ด.ญ.", "หมอ", "เฮีย", "เจ๊", "หลวง", "ท่าน")
# descriptions, not names: not checked
GENERIC = ("เด็ก", "ชาย", "หญิง", "ผู้", "คน", "นักเรียน", "สุนัข", "หมา", "แมว", "ลูก", "กลุ่ม", "ทหาร", "ตำรวจ",
           "พระภิกษุ", "พระสงฆ์", "ครูผู้", "ครูใหญ่", "ชาว", "แม่", "พ่อ", "เพื่อน", "หนุ่ม", "สาว", "ชายหนุ่ม")
_THAI = re.compile(r"[฀-๿]")
_SILENT_END = re.compile(r"[ก-ฮ]์$")     # a final consonant with the silent mark (การันต์)
_SPLIT = re.compile(r"\s*[:：(（\[=—–]\s*|\s+-\s+")


def nospace(text: str) -> str:
    return "".join((text or "").split())


def name_of(entry: str) -> str:
    """'จันแจ่ม: เด็กหญิงผมสั้น' -> 'จันแจ่ม' (also 'name (…)', 'name — …')."""
    return _SPLIT.split((entry or "").strip(), maxsplit=1)[0].strip()


def core(name: str) -> str:
    n = nospace(name)
    for h in HONORIFICS:
        if n.startswith(h) and len(n) > len(h) + 1:
            return n[len(h):]
    return n


def _bigrams(t: str) -> set[str]:
    return {t[i:i + 2] for i in range(len(t) - 1)} or ({t} if t else set())


def similar(a: str, b: str, threshold: float = 0.6) -> bool:
    x, y = _bigrams(a), _bigrams(b)
    return bool(x and y) and 2 * len(x & y) / (len(x) + len(y)) >= threshold


def given_names(text: str) -> list[str]:
    """The `names` setting: 'name: description; name2: ...' (or one per line) -> ['name — description', ...]."""
    out = []
    for part in re.split(r"[;\n]+", text or ""):
        part = part.strip()
        if not part:
            continue
        n = name_of(part)
        rest = part[len(n):].lstrip(" :：-—–=(").rstrip(")").strip()
        out.append(f"{n} — {rest}" if rest else n)
    return out


def transcript_text(t: Transcript) -> str:
    return " ".join(seg.text for seg in t.segments if seg.text and seg.text.strip())


def cast_names(t: Transcript, s: Settings, llm: LLMClient) -> tuple[list[str], Usage]:
    """The cast pass: ['name — who', ...] for names that are spoken in the transcript (checked in code)."""
    lines = []
    for seg in t.segments:
        if seg.text and seg.text.strip():
            who = f"{seg.speaker}: " if seg.speaker else ""
            lines.append(f"[{int(seg.start // 60)}:{int(seg.start % 60):02d}] {who}{seg.text.strip()}")
    text = "\n".join(lines)[: s.cast_max_chars]
    reply, usage = llm.chat_json(CAST_SYSTEM, f"Dialogue language: {t.language}.\nTRANSCRIPT:\n{text}", None,
                                 CAST_SCHEMA, "cast")
    spoken = nospace(transcript_text(t))
    out, seen = [], set()
    for item in reply.get("names") or []:
        if not isinstance(item, dict):
            continue
        n = name_of(str(item.get("name") or ""))
        if not n or nospace(n) in seen or nospace(n) not in spoken:
            continue
        seen.add(nospace(n))
        who = " ".join(str(item.get("who") or "").split())[:120]
        out.append(f"{n} — {who}" if who else n)
    return out[:30], usage


class NameCheck:
    """Which Thai names the writer may use: known ones (cast pass, given) and any that occur in the transcript."""

    def __init__(self, transcript: Optional[Transcript], known: list[str]):
        self.spoken = nospace(transcript_text(transcript)) if transcript is not None else ""
        self.known = [nospace(name_of(k)) for k in known if name_of(k)]
        self.known_cores = [core(k) for k in self.known]
        self.rejected: dict[str, int] = {}

    @staticmethod
    def checkable(name: str) -> bool:
        n = nospace(name)
        return bool(n) and bool(_THAI.search(n)) and not n.startswith(GENERIC) and len(n) <= 20

    def ok(self, name: str) -> bool:
        n = nospace(name)
        if not self.checkable(n) or n in self.known:
            return True
        c = core(n)
        bare = _SILENT_END.sub("", c)               # "ดำรงค์" (model) vs "ดำรง" (speech recognition)
        if len(c) < 2 or c in self.spoken or n in self.spoken or (len(bare) >= 2 and bare in self.spoken):
            return True
        return any(c in k or k in c or similar(c, k) for k in self.known_cores if len(k) >= 2)

    def reject(self, name: str) -> None:
        n = nospace(name)
        self.rejected[n] = self.rejected.get(n, 0) + 1

    def in_line(self, text: str) -> list[str]:
        t = nospace(text)
        return [n for n in self.rejected if n in t]
