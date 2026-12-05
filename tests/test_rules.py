import json

import pytest

from dscribe_ad.config import Settings
from dscribe_ad.rules import NBTC_RULES, english_flags, rule_name, style_problems
from dscribe_ad.writer import system_prompt


def test_example_lines_follow_the_standard(contracts_dir):
    ad = json.loads((contracts_dir / "ad_output.example.json").read_text(encoding="utf-8"))
    for seg in ad["segments"]:
        assert style_problems(seg["text"]) == [], seg["text"]


@pytest.mark.parametrize("text, key", [
    ("หน้าจอแสดงภาพผู้หญิงคนหนึ่ง", "ภาพ"),                 # 3.10
    ("เขาเห็นรถคันหนึ่ง", "เห็น"),                           # 3.10
    ("ชายคนหนึ่งปรากฏตัวที่ประตู", "ปรากฏ"),                 # 3.10
    ("เธอกำลังเดินไปที่ตู้", "กำลัง"),                       # 3.3
    ("ซูมเข้าไปที่ใบหน้าของเขา", "filmmaking term"),         # 6.3
    ("เขาเดินไปทางทิศเหนือ", "compass direction"),           # 2
    ("เธอสวมชุดสีฟ้าอมเขียว", "mixed colour"),               # 2, 6.2
    ("รถสีเหลืองขี้ม้าจอดอยู่", "mixed colour"),
    ("เชือกยาว 7.3 เมตร", "decimal"),                        # 2, 6.2
    ("เธอยิ้มค่ะ", "polite particle"),
    ('ขึ้นข้อความว่า "มูลนิธิเบลนเดอร์ เพรสเซนตส์"', "English word spelt"),     # 3.9: translate, not spell
    ('ขึ้นข้อความ "ครีเอทด์ วิธ เดอะ ฟรี โอเพน โซส โปรแกรม"', "English word spelt"),
    # Thai drama pilot (2026-11-28): a camera angle and screen transitions that got through
    ("มุมเงยขึ้นฟ้า ต้นไม้สูงใหญ่", "filmmaking term"),
    ("จอค่อยๆ เบลอ", "filmmaking term"),
    ("จอเบลอเปลี่ยนเป็นห้องเรียน", "filmmaking term"),
    ("หน้าจอค่อย ๆ เบลอ แล้วเปลี่ยนเป็นตลาด", "filmmaking term"),
    # rerun of the pilot (2026-11-28): the prompt's new-scene mark and facing the camera
    ("ฉากใหม่ ในโรงยิม มีป้ายเขียนว่า ชมรมมวย", "ฉากใหม่"),
    ("ครูสองคนยืนคู่กันยิ้มให้กล้อง", "filmmaking term"),
    ("ครูผู้หญิงยืนหันหลังให้กล้อง", "filmmaking term"),
    # pilot run 3 (2026-11-28): other scene labels, close-up, "school" spelt in Thai letters
    ("ฉากเปลี่ยนเป็นห้องเรียนกว้าง ครูเล็กยืนหน้าชั้น", "ฉากเปลี่ยน"),
    ("ฉากเปิดเรื่อง โลโก้สถานีโทรทัศน์", "ฉากเปิดเรื่อง"),
    ("อับดุลนั่งหันหลัง มุมใกล้", "filmmaking term"),
    ("ป้ายเขียนว่า โรงเรียนกลั่นสุข และ แคลนซุก สคูล", "English word spelt"),
    # ข.ขยับ (2026-12-04): facing the camera in other words, and a close-up label left at the start
    ("โค้ชเป้งหันหน้ามาทางกล้อง ยิ้ม", "filmmaking term"),
    ("เด็กหญิงหันมาหากล้องแล้วโบกมือ", "filmmaking term"),
    ("ชายยิ้มใส่กล้อง", "filmmaking term"),
    ("ใกล้ โค้ชเป้งยังคงท่าเดิม มือซ้ายจับท้ายทอย", "filmmaking term"),
    ("ระยะใกล้ มือจับไข่สีขาว", "filmmaking term"),
    ("ภาพใกล้ ใบหน้าเด็กชาย", "filmmaking term"),
])
def test_each_rule_is_caught_and_named(text, key):
    problems = style_problems(text)
    assert problems and key in [rule_name(p) for p in problems]
    assert "NBTC" in problems[0] or key == "polite particle"


@pytest.mark.parametrize("text", [
    "เธอยื่นภาพถ่ายให้เขา",              # a photograph is an object, not "the picture"
    "เขาให้กำลังใจเธอ",                  # encouragement
    "ขึ้นคำบรรยายใต้ภาพว่า ยินดีต้อนรับ",  # the standard's own wording for subtitles
    "เชือกยาว 7 เมตร",
    "ป่านเดินไปที่ตู้สีแดง",              # the standard's own example
    "มูลนิธิเบลนเดอร์นำเสนอ",             # translated, with only the name in Thai letters (3.9)
    "เธอเดินเข้าห้างเดอะมอลล์",            # a brand name written as one word is not flagged
    "จี๊ด เด็กหญิงผมเปีย เงยหน้ามองคุณหญิงพรรณราย",
    "สายตาของเธอพร่าเบลอ",                # blurred eyes, not a screen transition
    "น้อยจ้องจอโทรศัพท์",                 # a phone screen
    "รายชื่อผู้ช่วยผู้กำกับและผู้กำกับภาพ",     # a credit: director of photography
    "มุกติดกล้องบนรถบังคับ",               # a camera in the story
    "สุนัขยืนอยู่ในระยะใกล้ประตู",            # nearby, not a close-up
    "ฉากหลังเป็นภูเขา",                   # a background, not a scene label
    "ใกล้ประตูมีรองเท้าวางอยู่",              # near the door, not a close-up label
    "ใกล้ๆ ประตูมีรองเท้าวางอยู่",            # near the door
    "ชายถือกล้องถ่ายรูปไว้ที่หน้าอก",          # a camera in the story
    "เด็กชายมองผ่านกล้องโทรทรรศน์",          # a telescope
    "ชี้ไปที่กล้องวงจรปิดบนเสา",              # CCTV in the story
])
def test_allowed_wording_is_not_flagged(text):
    assert style_problems(text) == []


def test_leaks_are_only_talk_about_the_video():
    from dscribe_ad.rules import leaks
    assert leaks("หน้าจอเบลอแล้วเปลี่ยนเป็นตลาด") and leaks("ฉากใหม่ ในโรงยิม")
    assert leaks("เธอกำลังเดินไปที่ตู้") == []                     # a minor style problem, not a leak
    assert leaks("ครูยืนหน้าห้อง") == []


def test_english_flags():
    assert {"we see", "camera"} <= set(english_flags("We see a man. The camera moves left."))
    assert english_flags("A woman walks in.") == []


def test_standard_is_in_the_writer_prompt():
    p = system_prompt(Settings())
    assert "NBTC" in p and all(r in p for r in NBTC_RULES)
    assert "ย้อนอดีต" in p and "หน้าจอ" in p and "new scene" in p
    assert "แสดงโดย" in p and "ACTORS" in p                 # cast captions name actors, not characters
