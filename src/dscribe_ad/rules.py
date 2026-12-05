"""NBTC (กสทช.) audio-description standard: the rules for the writer's prompt and the checks done in code.

Mapping of every clause: docs/nbtc/README.md. Two levels of code check:
- hard (thai.script_problem): a Thai line with other scripts is never read; it is fixed or dropped;
- style (style_problems below): a flagged line is sent back with the reason; if still flagged after the retries it is
  kept and counted in meta.nbtc_flags, so nothing important is lost over wording.

Thai has no spaces between words, so checks match substrings; words that legitimately contain a banned one
(ภาพถ่าย "photograph", กำลังใจ "encouragement", …) are allowed explicitly.
"""

from __future__ import annotations

import re

from .thai import POLITE_PARTICLES

# Rules given to the model (writer.py). Clause numbers refer to the standard (docs/nbtc/).
NBTC_RULES = [
    "Priorities (1(2), 6.1): first what drives the story (a key object, e.g. a knife in a detective story); then "
    "place and time changes (a new scene: say the new place first; a flashback: \"ย้อนอดีต …\"; time of day: "
    "เช้าตรู่, ยามเย็น, ดึกสงัด); who is speaking or newly present; actions and facial expressions; on-screen text "
    "(titles, signs, logos, credits, phone numbers): Thai text and numbers read exactly, foreign text as in the "
    "foreign-text rule below.",
    "Opening titles and credits (6.1, 1(1)): only the main information, such as the title and who presents it, "
    "within the pause; never the whole credit card word for word.",
    "Do not overload a pause (1(3)): a short pause gets a short phrase; a long pause may carry two or three related "
    "details in one or two clear sentences, as long as they fit; silence is fine when nothing new happens.",
    "Never (6.3): spoil what happens next; explain motives or judge; use filmmaking terms (camera, angle, pan, zoom, "
    "fade, cut, close-up, low angle, \"the screen blurs\", \"the view widens\": มุมกล้อง, มุมมอง, มุมเงย, ซูม, "
    "แพน, เฟด, ภาพตัด, ภาพระยะใกล้, จอเบลอ). For a transition, say where and when the story is now. Describe the "
    "thing itself instead (\"ประตูไม้สีเข้ม\", not a close-up of it). For a dream or memory say \"ในความฝัน …\", "
    "\"ในความคิด …\".",
    "Less necessary (6.2): sizes as round numbers (\"ยาว 7 เมตร\", not 7.3); common colours only (สีแดง, สีเขียว; "
    "light/dark is fine; never mixed shades like สีฟ้าอมเขียว, สีเหลืองขี้ม้า); no difficult words; no familiar "
    "sounds; skin colour, race, religion or cultural background only if the story needs it, and never in a mocking "
    "or demeaning way.",
    "People (2, 3.7): body type, complexion, hair, clothing, position and movement when useful. A person whose name "
    "is not known yet: a short visual description (\"เด็กหญิงผมเปีย\"). When the name becomes known, once say name "
    "plus description (\"จี๊ด เด็กหญิงผมเปีย\"), then only the name, always the same single name. Use เขา / เธอ / "
    "มัน once the person or thing has been named. Use เรา only when a presenter addresses the viewer directly.",
    "Directions (2): ซ้าย, ขวา, ด้านหน้า, ด้านหลัง, near or far; never compass directions (ทิศเหนือ …); a clock "
    "direction only after left/right.",
    "Thai language (3.1-3.8): semi-formal spoken Thai, simple and short, grammatical sentences (a phrase only when the "
    "pause is very short); no slang, dialect, literary or poetic words, metaphors or similes. Present tense without "
    "\"กำลัง\" (\"ป่านเดินไปที่ตู้สีแดง\"). Specific verbs: เดินกร่าง, สาวเท้า, เดินกระเผลก, นั่งเหม่อ, นั่งแหมะ, "
    "น้ำตาเอ่อ, น้ำตาริน, โบกมือ, ยื่นมือ, หั่น, สับ. Join two actions with ขณะที่ only when needed.",
    "Words to avoid (3.10): never \"เห็น\", \"ภาพ\" or \"ปรากฏ\"; describe the action directly, or say \"หน้าจอ\" "
    "(\"หน้าจอเปลี่ยนเป็นสีดำ\").",
    "Foreign text (3.9): translate ordinary words into Thai (\"presents\" -> นำเสนอ, \"directed by\" -> กำกับโดย, "
    "\"made with\" -> สร้างด้วย, Mojave Desert -> ทะเลทรายโมฮาวี). Write only names, brands and titles in Thai "
    "letters, with the usual Thai spelling (Paragon -> พารากอน, Netflix -> เน็ตฟลิกซ์). Never spell out ordinary "
    "English words in Thai letters (not เพรสเซนต์, เดอะ, วิธ). Thai script only, since the line is spoken. Subtitles "
    "of foreign speech: \"ขึ้นคำบรรยายใต้ภาพว่า …\" or \"ข้อความ …\".",
    "Fit the programme (1(4), genre note): match its tone; what matters depends on the genre (cooking: food and "
    "technique; fashion: clothing and hair).",
]

_ALLOWED_PHRASES = ("คำบรรยายใต้ภาพ", "ภาพถ่าย", "รูปภาพ", "ภาพวาด", "ภาพเขียน", "ภาพยนตร์", "ภาพประกอบ",
                    "กำลังใจ", "พละกำลัง", "ใช้กำลัง", "กำลังกาย", "ความเห็น",
                    "ผู้กำกับภาพ")                   # a credit (director of photography), pilot 2026-11-28
_BANNED_WORDS = {
    "เห็น": "uses \"เห็น\" (NBTC 3.10: describe the action directly)",
    "ภาพ": "uses \"ภาพ\" (NBTC 3.10: describe directly, or say หน้าจอ)",
    "ปรากฏ": "uses \"ปรากฏ\" (NBTC 3.10: describe directly)",
    "กำลัง": "uses \"กำลัง\" (NBTC 3.3: plain present tense, e.g. เดินไป)",
    # the prompt's "new scene" mark, read out in 16 lines of one pilot episode (2026-11-28)
    "ฉากใหม่": "uses \"ฉากใหม่\" (NBTC 6.1: say the new place and time; the new-scene mark is only a note)",
    # other scene labels, pilot run 3 (2026-11-28)
    "ฉากเปลี่ยน": "uses \"ฉากเปลี่ยน\" (NBTC 6.1, 6.3: say the new place and time, not the change of scene)",
    "ฉากเปิดเรื่อง": "uses \"ฉากเปิดเรื่อง\" (NBTC 6.1, 6.3: describe what is shown, not the scene)",
}
_FILMIC = ("มุมกล้อง", "แพนกล้อง", "กล้องแพน", "กล้องเคลื่อน", "ซูม", "เฟด", "โคลสอัพ", "โคลส-อัพ", "โคลสอัป",
           "ภาพตัด", "ตัดภาพ", "มุมต่ำ", "มุมสูง", "สโลว์โมชั่น", "ดิสโซลฟ์",
           # added after the first LANTA run, where "มุมมองขยายออก" (the view widens) got through
           "มุมมอง", "ภาพขยาย", "ภาพระยะใกล้", "ภาพมุมกว้าง", "มุมกว้าง", "ช็อต",
           # added after the Thai drama pilot (2026-11-28), where "มุมเงยขึ้นฟ้า" got through
           "มุมเงย", "มุมก้ม", "ตัดสลับ",
           # facing the camera ("ยิ้มให้กล้อง", "ยืนหันหลังให้กล้อง"); a camera in the story ("ติดกล้องบนรถ") is fine
           "ให้กล้อง", "มองกล้อง", "เข้ากล้อง", "หน้ากล้อง",
           # close-up in Thai words, pilot run 3: "ฉากเปลี่ยนเป็นมุมใกล้"
           "มุมใกล้")
# screen transitions: "จอเบลอ", "จอค่อยๆ เบลอ", "หน้าจอค่อย ๆ พร่า" (pilot 2026-11-28); a blurred object or eyes
# ("สายตาพร่าเบลอ") are allowed
_SCREEN_BLUR = re.compile(r"จอ\s*(?:ค่อย\s*ๆ\s*)?(?:เบลอ|พร่า)")
# facing the camera, any wording (ข.ขยับ, 2026-12-04: "หันหน้ามาทางกล้อง" got through the word list above);
# a camera or lens that is part of the story stays allowed
_FACING_CAMERA = re.compile(r"(?:ทาง|หา|ที่|ตรง|ใส่|ต่อ|ไปยัง)\s*กล้อง"
                            r"(?!ถ่าย|โทรทรรศน์|จุลทรรศน์|ส่องทางไกล|วงจรปิด|วิดีโอ|ฟิล์ม|ดิจิทัล|มือถือ)")
# a close-up label at the start of a line, also what is left when a fix removes "ภาพ" from "ภาพใกล้"
# (ข.ขยับ, 2026-12-04: "ใกล้ โค้ชเป้งยังคงท่าเดิม ..."); "ใกล้ประตู" and "ใกล้ๆ ประตู" (near the door) are not labels
_CLOSE_UP_LABEL = re.compile(r"^\s*(?:ภาพ|มุม)?\s*(?:ระยะ)?\s*ใกล้\s+(?=\S)")
# ordinary English words spelt out in Thai letters as separate words (NBTC 3.9 asks for a translation); joined
# brand names such as เดอะมอลล์ are not separate words, so they are not caught
_SPELT_ENGLISH = {"เดอะ", "วิธ", "ออฟ", "แอนด์", "ฟรอม", "เพรสเซนต์", "เพรสเซนตส์", "เพรสเซ้นท์", "พรีเซนต์",
                  "พรีเซนตส์", "ครีเอท", "ครีเอทด์", "ครีเอเต็ด", "ไดเร็คเต็ด", "โปรดิวซ์ด",
                  "สคูล", "สกูล"}                    # "school" on a sign, pilot run 3: translate it (โรงเรียน)
_WORD_SPLIT = re.compile(r"[\s\"'“”‘’:;,.!?()\[\]…-]+")
_COMPASS = ("ทิศเหนือ", "ทิศใต้", "ทิศตะวันออก", "ทิศตะวันตก")
_MIXED_COLOUR = re.compile(r"สี[฀-๿]{1,8}?อม(?:เขียว|ฟ้า|ม่วง|น้ำตาล|ชมพู|แดง|เหลือง|ส้ม|เทา|ดำ|ขาว)|ขี้ม้า")
_DECIMAL_SIZE = re.compile(r"\d+[.,]\d+\s*(?:มิลลิเมตร|เซนติเมตร|กิโลเมตร|เมตร|กิโลกรัม|กรัม|ฟุต|นิ้ว|ลิตร)")
_EN_FLAGS = re.compile(r"\b(?:we (?:can )?see|the (?:image|picture|frame|shot) |camera|zoom|pans?\b|fades?\b|"
                       r"close-?up|(?:the )?view (?:widens|narrows|shifts|cuts)|wide shot|(?:is|are) \w+ing)\b", re.I)


def style_problems(text: str) -> list[str]:
    """NBTC style problems in a Thai line (empty list: none). Each message names the clause."""
    text = text or ""
    probe = text
    for ok in _ALLOWED_PHRASES:
        probe = probe.replace(ok, " ")
    out = [msg for word, msg in _BANNED_WORDS.items() if word in probe]
    film = [w for w in _FILMIC if w in text] + [m.group(0) for m in _SCREEN_BLUR.finditer(text)]
    film += [m.group(0) for m in _FACING_CAMERA.finditer(text)]
    film += [m.group(0).strip() for m in _CLOSE_UP_LABEL.finditer(text)]
    film = list(dict.fromkeys(film))
    if film:
        out.append(f"filmmaking term {', '.join(film)} (NBTC 6.3, 3.10: describe what happens instead)")
    compass = [w for w in _COMPASS if w in text]
    if compass:
        out.append(f"compass direction {', '.join(compass)} (NBTC 2: use ซ้าย / ขวา / หน้า / หลัง)")
    if _MIXED_COLOUR.search(text):
        out.append("mixed colour shade (NBTC 2, 6.2: use a common colour, light or dark)")
    if _DECIMAL_SIZE.search(text):
        out.append("exact size with a decimal (NBTC 2, 6.2: round to a whole number)")
    spelt = sorted({w for w in _WORD_SPLIT.split(text) if w in _SPELT_ENGLISH})
    if spelt:
        out.append(f"English word spelt in Thai letters {', '.join(spelt)} (NBTC 3.9: translate it; only names "
                   f"are written in Thai letters)")
    if text.rstrip(".!?… ").endswith(POLITE_PARTICLES):
        out.append("ends with a polite particle (ครับ/ค่ะ), which AD does not use")
    return out


# problems that make a line talk about the video instead of the story: such a wording is never read out
# (2026-12-05: "หน้าจอเบลอแล้วเปลี่ยนเป็น..." and "...หน้าจอเบลอเป็นโลโก้รายการ" were kept after the fix rounds)
LEAK_RULES = frozenset({"filmmaking term", "ฉากใหม่", "ฉากเปลี่ยน", "ฉากเปิดเรื่อง"})


def leaks(text: str) -> list[str]:
    """The style problems of a Thai wording that talk about the video (see LEAK_RULES)."""
    return [p for p in style_problems(text) if rule_name(p) in LEAK_RULES]


def rule_name(message: str) -> str:
    """Short key for counting flags: the quoted word or the kind of problem."""
    m = re.match(r'uses "([^"]+)"', message)
    if m:
        return m.group(1)
    if "not heard in the dialogue" in message:
        return "unknown name"
    for key in ("filmmaking term", "compass direction", "English word spelt", "mixed colour", "decimal",
                "polite particle"):
        if key in message:
            return key
    return "other"


def english_flags(text: str) -> list[str]:
    """Filmmaking or 'we see' wording in an English line (counted only; Thai is the language read out)."""
    return sorted({m.group(0).lower().strip() for m in _EN_FLAGS.finditer(text or "")})
