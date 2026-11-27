import json

import pytest

from dscribe_ad.contracts import (AD_SCHEMA, ASR_SCHEMA, ContractError, load_transcript_file, overlaps_speech,
                                  parse_ad, parse_transcript)


def test_example_transcript_parses(contracts_dir):
    t = load_transcript_file(contracts_dir / "asr_input.example.json")
    assert t.schema_ == ASR_SCHEMA and t.language == "th" and len(t.segments) == 4
    assert [s.id for s in t.segments] == [1, 2, 3, 4]
    assert t.segments[0].speech() == (4.10, 6.40)          # from the word times


def test_example_ad_parses_and_never_overlaps_speech(contracts_dir):
    t = load_transcript_file(contracts_dir / "asr_input.example.json")
    ad = parse_ad((contracts_dir / "ad_output.example.json").read_bytes())
    assert ad.schema_ == AD_SCHEMA and len(ad.segments) == 4
    assert overlaps_speech(ad, t) == []
    again = parse_ad(ad.to_json())                          # round trip keeps everything
    assert again == ad
    assert json.loads(ad.to_json())["schema"] == AD_SCHEMA  # written with the agreed key name


def test_v2_output_is_in_milliseconds_without_text_en_or_between_asr(contracts_dir):
    # NECTEC-A-MED's request of 2026-11-27: id, start, end (ms), max_seconds, text; no text_en, no between_asr
    raw = json.loads((contracts_dir / "ad_output.example.json").read_text(encoding="utf-8"))
    assert raw["schema"] == "dscribe.ad/v2"
    for seg in raw["segments"]:
        assert {"id", "start", "end", "max_seconds", "text"} <= set(seg)
        assert "text_en" not in seg and "between_asr" not in seg
        assert isinstance(seg["start"], int) and isinstance(seg["end"], int)
        assert abs((seg["end"] - seg["start"]) / 1000 - seg["max_seconds"]) < 0.002
    assert all(isinstance(x["start"], int) for k in ("skipped_gaps", "shots", "scenes") for x in raw[k])
    out = json.loads(parse_ad(raw).to_json())
    assert "text_en" not in out["segments"][0] and "between_asr" not in out["segments"][0]


def test_v1_output_is_refused():
    with pytest.raises(ContractError, match="schema"):
        parse_ad({"schema": "dscribe.ad/v1", "duration": 10.0, "segments": []})


def test_words_are_tighter_than_the_segment():
    t = parse_transcript({"language": "en", "segments": [
        {"start": 1.0, "end": 5.0, "text": "hi there", "words": [{"start": 1.6, "end": 2.0, "word": "hi"},
                                                                 {"start": 2.1, "end": 2.9, "word": "there"}]}]})
    assert t.speech() == [(1.6, 2.9)]


def test_segments_are_sorted_and_numbered_when_ids_are_missing():
    t = parse_transcript({"language": "th", "segments": [{"start": 5, "end": 6, "text": "b"},
                                                         {"start": 1, "end": 2, "text": "a"}]})
    assert [(s.id, s.text) for s in t.segments] == [(1, "a"), (2, "b")]


@pytest.mark.parametrize("bad, field", [
    ({"language": "th", "segments": [{"start": 3, "end": 2}]}, "segments.0"),
    ({"segments": []}, "language"),
    ({"schema": "other/v9", "language": "th", "segments": []}, "schema"),
    ({"language": "th", "segments": [{"start": -1, "end": 2}]}, "segments.0.start"),
])
def test_bad_transcripts_name_the_field(bad, field):
    with pytest.raises(ContractError) as e:
        parse_transcript(bad)
    assert field in str(e.value)


def test_not_json_is_a_clear_error():
    with pytest.raises(ContractError, match="not valid JSON"):
        parse_transcript(b"{nope")


def _ad(**seg):
    base = {"id": 1, "start": 1000, "end": 3000, "max_seconds": 2.0, "text": "ก", "tts_seconds": 1.5}   # ms
    return {"duration": 10.0, "segments": [{**base, **seg}]}


@pytest.mark.parametrize("seg, msg", [
    ({"tts_seconds": 2.5}, "longer than max_seconds"),
    ({"max_seconds": 1.0}, r"must equal \(end - start\) / 1000"),
    ({"speed": 1.5}, "above tts.max_speed"),
    ({"end": 12000, "max_seconds": 11.0}, "ends after the video"),
])
def test_ad_checks(seg, msg):
    with pytest.raises(ContractError, match=msg):
        parse_ad(_ad(**seg))
