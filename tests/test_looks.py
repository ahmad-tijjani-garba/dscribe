from dscribe_ad.cast import NameCheck, name_of
from dscribe_ad.config import Settings
from dscribe_ad.contracts import parse_transcript
from dscribe_ad.llm import LLMClient, LLMConfig
from dscribe_ad.looks import moments, name_looks, with_looks

from conftest import DARK_GREEN, LIGHT_GREY, RED, make_video
from fake_llm import FakeLLM, completion

CFG = LLMConfig("https://openrouter.ai/api/v1", "sk-test", "qwen/qwen3.5-397b-a17b", retries=1)


def _t(*items):
    return parse_transcript({"language": "th", "segments": [
        {"id": k + 1, "start": a, "end": b, "text": x} for k, (a, b, x) in enumerate(items)]})


def test_moments_are_spread_over_the_programme():
    t = _t(*[(k * 10.0, k * 10.0 + 2.0, f"น้อย พูดครั้งที่ {k}") for k in range(7)], (80.0, 81.0, "ไม่มีชื่อ"))
    assert [seg.start for seg in moments(t, "น้อย", 3)] == [0.0, 30.0, 60.0]
    assert len(moments(t, "น้อย", 10)) == 7 and moments(t, "สายัน", 3) == []


def test_looks_come_from_frames_when_the_name_is_spoken(tmp_path):
    # pilot runs 4-5 (2026-11-28): without a clue to who is who, names went to the wrong people or to nobody
    video = make_video(tmp_path / "v.mp4", [RED, DARK_GREEN, LIGHT_GREY], 2.0)
    t = _t((0.2, 1.8, "น้อย มานี่"), (2.2, 3.8, "รองดำรงครับ"), (4.2, 5.8, "สายัน ไปไหน"))
    known = ["น้อย — ตัวเอก", "รองดำรง", "สายัน — เพื่อน", "มอม"]          # มอม is never spoken: no grid

    def reply(body):
        text = FakeLLM.user_text(body)
        assert "NAME 1: น้อย | image 1 | lines: [0:00] น้อย มานี่" in text
        return completion({"people": [
            {"name": "น้อย", "look": "เด็กชายสวมหมวกแก๊ปสีแดง", "sure": "high"},
            {"name": "รองดำรง", "look": "ชายผูกเนกไท ที่เป็นผู้ต้องสงสัย", "sure": "medium"},     # plot: dropped
            {"name": "สายัน", "look": "เด็กชายผมสั้น", "sure": "low"}]})                       # not sure: dropped

    fake = FakeLLM([reply])
    s = Settings(looks_per_call=6)
    looks, usage, errors = name_looks(t, known, video, s, LLMClient(CFG, fake.client(), sleep=lambda x: None),
                                      tmp_path)
    assert looks == {"น้อย": "เด็กชายสวมหมวกแก๊ปสีแดง"} and errors == [] and usage.calls == 1
    assert FakeLLM.images(fake.requests[0]) == 3 and (tmp_path / "looks" / "01.jpg").exists()
    assert fake.requests[0]["response_format"]["json_schema"]["name"] == "looks"
    out = with_looks(known, {**looks, "รองดำรง": "ชายผูกเนกไท"})
    assert out[:2] == ["น้อย — ตัวเอก; looks: เด็กชายสวมหมวกแก๊ปสีแดง", "รองดำรง — looks: ชายผูกเนกไท"]
    assert [name_of(e) for e in out] == ["น้อย", "รองดำรง", "สายัน", "มอม"]      # names still read right
    assert NameCheck(t, out).ok("รองดำรง")


def test_names_split_over_calls_and_a_failed_call_is_not_fatal(tmp_path):
    video = make_video(tmp_path / "v.mp4", [RED, DARK_GREEN, LIGHT_GREY], 2.0)
    t = _t((0.2, 1.8, "น้อย มานี่"), (2.2, 3.8, "รองดำรงครับ"), (4.2, 5.8, "สายัน ไปไหน"))
    fake = FakeLLM([(400, {"error": {"message": "bad image"}})])
    looks, usage, errors = name_looks(t, ["น้อย", "รองดำรง", "สายัน"], video, Settings(looks_per_call=2),
                                      LLMClient(CFG, fake.client(), sleep=lambda x: None), tmp_path)
    assert looks == {} and len(fake.requests) == 2 and len(errors) == 2 and "bad image" in errors[0]
    assert sorted(FakeLLM.images(b) for b in fake.requests) == [1, 2]
