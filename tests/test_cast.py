from dscribe_ad.cast import NameCheck, cast_names, clean_note, core, given_names, heard_near, name_of
from dscribe_ad.config import Settings
from dscribe_ad.contracts import parse_transcript
from dscribe_ad.llm import LLMClient, LLMConfig

from fake_llm import FakeLLM, completion

CFG = LLMConfig("https://openrouter.ai/api/v1", "sk-test", "qwen/qwen3.5-397b-a17b", retries=1)


def _t(*texts):
    return parse_transcript({"language": "th", "segments": [
        {"id": k + 1, "start": k * 2.0, "end": k * 2.0 + 1.0, "text": x} for k, x in enumerate(texts)]})


def test_names_are_read_from_entries_and_the_names_setting():
    assert name_of("จันแจ่ม: เด็กหญิงผมสั้น") == "จันแจ่ม" and name_of("มอม (สุนัขสีดำ)") == "มอม"
    assert name_of("น้อย — นักเรียน") == "น้อย" and name_of("Mali: woman in a raincoat") == "Mali"
    assert given_names("น้อย: เด็กชายหมวกแดง; จันแจ่ม: เด็กหญิงนวมแดง\nมอม") == [
        "น้อย — เด็กชายหมวกแดง", "จันแจ่ม — เด็กหญิงนวมแดง", "มอม"]
    assert given_names("  ") == [] and core("ครูสมาน") == "สมาน" and core("รองดำรง") == "ดำรง"


def test_made_up_names_are_caught_and_spoken_ones_pass():
    # Thai drama pilot (2026-11-28): จิ๋ม, ป๊ะป๋า and ครูเอิรธ์ were in neither the dialogue nor the professional AD
    c = NameCheck(_t("ครูสมานมาแล้ว", "รองดำรง ครับ", "จันแจ่ม ไปไหน"), ["ประพันธ์ — เด็กชายที่ถูกกล่าวหา"])
    assert all(c.ok(n) for n in ("ครูสมาน", "สมาน", "รองดำรง", "จันแจ่ม", "ประพันธ์"))
    assert c.ok("รองดำรงค์")                                  # same name, final silent letter added
    assert not any(c.ok(n) for n in ("จิ๋ม", "ป๊ะป๋า", "ครูเอิรธ์"))
    assert c.ok("เด็กชายหมวกแดง") and c.ok("ครูผู้หญิง") and c.ok("Mali")    # descriptions, non-Thai: not checked
    c.reject("จิ๋ม")
    assert c.in_line("จิ๋มยิ้มให้น้อย") == ["จิ๋ม"] and c.in_line("น้อยยิ้ม") == []


def test_cast_pass_keeps_only_names_that_are_spoken():
    fake = FakeLLM([completion({"names": [{"name": "มอม", "who": "สุนัขของบ้าน"}, {"name": "จิ๋ม", "who": "เด็ก"},
                                          {"name": "ครูสมาน", "who": "ครูประจำชั้น"}, {"name": "มอม", "who": "ซ้ำ"}]})])
    names, usage = cast_names(_t("มอม มานี่", "ครูสมานครับ"), Settings(),
                              LLMClient(CFG, fake.client(), sleep=lambda x: None))
    assert names == ["มอม — สุนัขของบ้าน", "ครูสมาน — ครูประจำชั้น"]
    assert usage.calls == 1
    body = fake.requests[0]
    assert "[0:00] มอม มานี่" in FakeLLM.user_text(body) and body["response_format"]["json_schema"]["name"] == "cast"
    assert FakeLLM.images(body) == 0


def test_plot_filter_for_notes_used_by_the_looks_step():
    # pilot run 3 (2026-11-28): the notes named the culprit, and one had Chinese characters inside
    assert clean_note("ครูสอนวิชาเกษตร เป็นผู้ก่อเหตุทำลายถ้วยรางวัล") == ""
    assert clean_note("นักเรียนที่ถูกกล่าวหา แต่จริงๆ แล้วเป็นผู้บริสุทธิ์") == ""
    assert clean_note("คนจรจัด 後來 ไปอยู่วัด") == "คนจรจัด ไปอยู่วัด"
    assert clean_note("ลูกน้องของสายัน") == "ลูกน้องของสายัน"
    assert clean_note("นักเรียนชื่อจริงของอับดุล ผู้กระทำความผิด") == ""          # pilot run 5
    from dscribe_ad.cast import tidy_note
    assert tidy_note("คนจรจัด 後來 ไปอยู่วัด") == "คนจรจัด ไปอยู่วัด"


def test_given_names_go_to_the_cast_pass_and_win_over_similar_ones():
    fake = FakeLLM([completion({"names": [{"name": "จันแจ๋ม", "who": "เด็กหญิง"}, {"name": "สายัน", "who": "คู่ปรับ"},
                                          {"name": "ครูสมาน", "who": "ครูคนใหม่ ที่ต่อมาจับคนร้ายได้"}]})])
    names, _ = cast_names(_t("จันแจ๋ม มานี่", "สายันอีกแล้ว", "ครูสมานครับ"), Settings(),
                          LLMClient(CFG, fake.client(), sleep=lambda x: None), given=["จันแจ่ม — เด็กหญิงนวมแดง"])
    # the misheard spelling is dropped; notes are kept as the model gave them (run 3's naming, 2026-11-29)
    assert names == ["สายัน — คู่ปรับ", "ครูสมาน — ครูคนใหม่ ที่ต่อมาจับคนร้ายได้"]
    assert "NAMES GIVEN: จันแจ่ม — เด็กหญิงนวมแดง" in FakeLLM.user_text(fake.requests[0])


def test_names_heard_near_the_slots_come_with_time_and_words():
    # pilot run 4 (2026-11-28): with no clue to who is who, names went to the wrong people
    t = _t("ไอ้สายัน มานี่", "รองดำรงครับ", "น้อยไปไหน", "สายันอีกแล้ว")          # at 0, 2, 4, 6 s
    known = ["สายัน — คู่ปรับ", "รองดำรง", "ดำรง", "น้อย (given)"]
    near = heard_near(t, known, 1.5, 5.5)
    assert near == ["0:02 รองดำรง: «รองดำรงครับ»", "0:04 น้อย: «น้อยไปไหน»"]   # not "ดำรง" again
    assert heard_near(t, known, 0.0, 10.0, limit=2) == ["0:00 สายัน: «ไอ้สายัน มานี่»", "0:02 รองดำรง: «รองดำรงครับ»"]
    assert heard_near(t, [], 0.0, 10.0) == []
