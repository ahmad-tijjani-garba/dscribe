import json
import re

import pytest

from dscribe_ad.config import Settings
from dscribe_ad.contracts import load_transcript_file, overlaps_speech, parse_ad
from dscribe_ad.service import describe

from conftest import DARK_GREEN, DARK_RED, LIGHT_GREY, RED, make_video
from fake_llm import FakeLLM, completion
from test_scheduler import FakeVoice


def _answer(body):
    ids = re.findall(r"SLOT (s\d{4})", body["messages"][1]["content"][0]["text"])
    lines = [{"slot_id": i, "importance": 2, "th_full": "ผู้หญิงในเสื้อกันฝนสีเหลืองเดินเข้ามา",
              "th_short": "ผู้หญิงเดินเข้ามา", "en_full": "A woman in a yellow raincoat walks in.",
              "en_short": "A woman walks in."} for i in ids]
    return completion({"lines": lines, "characters": []}, cost=0.0007)


@pytest.fixture
def clip(tmp_path):
    video = make_video(tmp_path / "v.mp4", [RED, DARK_GREEN, LIGHT_GREY, DARK_RED], 3.0)      # 12 s, cuts 3/6/9
    asr = tmp_path / "asr.json"
    asr.write_text(json.dumps({"schema": "dscribe.asr/v1", "video_id": "t1", "language": "th", "duration": 12.0,
                               "segments": [{"id": 1, "start": 4.0, "end": 5.5, "text": "สวัสดีค่ะ"}]},
                              ensure_ascii=False), encoding="utf-8")
    return video, asr


def test_whole_service_gives_a_valid_result(clip, tmp_path):
    video, asr = clip
    fake = FakeLLM([_answer])
    s = Settings(llm_api_key="sk-test")
    ad = describe(video, asr, tmp_path / "work", s, fake.client(), FakeVoice())
    t = load_transcript_file(asr)
    assert ad.segments and overlaps_speech(ad, t) == []
    for seg in ad.segments:
        assert seg.tts_seconds <= seg.max_seconds + 1e-6 and seg.text.startswith("ผู้หญิง")
        assert seg.text_en and seg.between_asr in ((None, 1), (1, None))
    assert ad.video_id == "t1" and ad.language == "th" and ad.tts.voice == "fake"
    m = ad.meta
    assert m["model"] == "qwen/qwen3.5-397b-a17b" and m["llm_calls"] == 1 and m["llm_cost_usd"] == pytest.approx(0.0007)
    assert m["thai_check"]["passed"] >= 1 and m["tts_fit"]["fitted"] == len(ad.segments)
    assert m["nbtc_flags"]["checked"] >= 1 and m["nbtc_flags"]["flagged"] == 0 and "nbtc-2026-11-26" in m["rules"]
    assert set(m["stage_seconds"]) >= {"fetch", "shots", "pauses", "frames", "write", "timing"}
    again = parse_ad(ad.to_json())                     # the JSON we hand back passes our own contract check
    assert again.segments == ad.segments and json.loads(ad.to_json())["schema"] == "dscribe.ad/v1"


def test_model_failure_is_reported_in_skipped_gaps(clip, tmp_path):
    video, asr = clip
    fake = FakeLLM([(400, {"error": {"message": "bad request"}})])
    ad = describe(video, asr, tmp_path / "work", Settings(llm_api_key="sk-test"), fake.client(), FakeVoice())
    assert ad.segments == [] and {g.reason for g in ad.skipped_gaps} == {"model_error"}
    assert "bad request" in ad.meta["errors"][0]


def test_english_only(clip, tmp_path):
    video, asr = clip
    ad = describe(video, asr, tmp_path / "work", Settings(llm_api_key="sk-test", languages="en"),
                  FakeLLM([_answer]).client())
    assert ad.segments and ad.segments[0].text.startswith("A woman") and ad.segments[0].text_en is None
    assert ad.tts.engine == "estimate"
