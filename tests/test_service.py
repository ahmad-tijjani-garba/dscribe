import json

from dscribe_ad.cli import main
from dscribe_ad.config import Settings
from dscribe_ad.service import plan, write_plan

from conftest import DARK_GREEN, DARK_RED, LIGHT_GREY, RED, make_video


def _asr(tmp_path, segments, duration=None):
    p = tmp_path / "asr.json"
    body = {"schema": "dscribe.asr/v1", "language": "th", "segments": segments}
    if duration:
        body["duration"] = duration
    p.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
    return p


def test_plan_end_to_end(tmp_path):
    video = make_video(tmp_path / "v.mp4", [RED, DARK_GREEN, LIGHT_GREY, DARK_RED], 3.0)   # 12 s, cuts at 3, 6, 9 s
    asr = _asr(tmp_path, [{"start": 4.0, "end": 5.5, "text": "สวัสดีค่ะ"}], duration=12.0)
    p = plan(video, asr, tmp_path / "work", Settings())
    assert [round(s.start) for s in p.shots] == [0, 3, 6, 9]
    assert [(g.start, g.end) for g in p.gaps] == [(0.0, 3.75), (5.75, 12.0)]
    # pauses are split at the shot cuts (3, 6, 9 s); pieces under 1.2 s (3.0-3.75, 5.75-6.0) are dropped,
    # and a second slot in the same pause starts 0.3 s after the cut
    assert [(round(s.start, 1), round(s.end, 1)) for s in p.slots] == [(0.0, 3.0), (6.0, 9.0), (9.3, 12.0)]
    assert p.slots[1].window == (2.0, 9.0)
    assert set(p.grids) == {s.id for s in p.slots} and all(g.exists() for g in p.grids.values())
    d = json.loads(write_plan(p, tmp_path / "plan.json").read_text(encoding="utf-8"))
    assert d["slots"][0]["grid"] == "s0001.jpg" and d["warnings"] == []


def test_plan_warns_when_lengths_disagree(tmp_path, video_6s):
    asr = _asr(tmp_path, [{"start": 1.0, "end": 2.0, "text": "ก"}], duration=60.0)
    p = plan(video_6s, asr, tmp_path / "work", Settings(), grids=False)
    assert p.warnings and "differs" in p.warnings[0] and p.grids == {}


def test_warns_when_a_long_video_has_almost_no_speech(tmp_path):
    video = make_video(tmp_path / "long.mp4", [RED, DARK_GREEN], 35.0, size=(64, 36))            # 70 s
    asr = _asr(tmp_path, [{"start": 10.0, "end": 11.0, "text": "ก"}])
    p = plan(video, asr, tmp_path / "work", Settings(), grids=False)
    assert any("only 1 s of speech" in w for w in p.warnings)


def test_cli_plan_and_validate(tmp_path, video_6s, contracts_dir, capsys):
    asr = _asr(tmp_path, [{"start": 2.5, "end": 3.5, "text": "ก"}])
    assert main(["plan", "--video", str(video_6s), "--asr", str(asr), "-o", str(tmp_path / "o")]) == 0
    assert (tmp_path / "o" / "plan.json").exists()
    assert main(["validate", str(contracts_dir / "asr_input.example.json"),
                 "--ad", str(contracts_dir / "ad_output.example.json")]) == 0
    assert "none over speech" in capsys.readouterr().out
    bad = tmp_path / "bad.json"
    bad.write_text('{"segments": []}')
    assert main(["validate", str(bad)]) == 1
