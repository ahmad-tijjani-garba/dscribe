import pytest

from dscribe_ad.config import Settings
from dscribe_ad.contracts import Shot, load_transcript_file, parse_transcript
from dscribe_ad.pauses import find_gaps, plan_slots

S = Settings()


def _shots(bounds):
    return [Shot(id=k, start=a, end=b) for k, (a, b) in enumerate(zip(bounds, bounds[1:]), 1)]


def test_example_pauses(contracts_dir):
    t = load_transcript_file(contracts_dir / "asr_input.example.json")
    gaps, skipped = find_gaps(t, 36.0, S)
    # no margin at the very start and end of the video; 0.25 s next to speech
    assert [(g.start, g.end) for g in gaps] == [(0.0, 3.85), (8.45, 15.25), (19.55, 26.75), (30.45, 36.0)]
    assert [(g.before, g.after) for g in gaps] == [(None, 1), (2, 3), (3, 4), (4, None)]
    assert [(k.start, k.end, k.reason) for k in skipped] == [(6.4, 7.0, "too_short")]


def test_example_slots_split_at_shot_cuts(contracts_dir):
    t = load_transcript_file(contracts_dir / "asr_input.example.json")
    gaps, _ = find_gaps(t, 36.0, S)
    shots = _shots([0.0, 4.0, 11.2, 19.4, 23.1, 30.3, 36.0])
    slots = plan_slots(gaps, shots, S)
    assert [(s.start, s.end) for s in slots] == [
        (0.0, 3.85), (8.45, 11.2), (11.5, 15.25), (19.55, 23.1), (23.4, 26.75), (30.45, 36.0)]
    assert [s.id for s in slots] == [f"s{k:04d}" for k in range(1, 7)]
    first = slots[1]                       # first slot of its pause looks back under the dialogue
    assert first.window == (4.45, 11.2) and first.between_asr == (2, 3) and first.shot_ids == [2]
    assert slots[2].window == (11.5, 15.25) and slots[2].shot_ids == [3]


def test_overlapping_speakers_are_one_run():
    t = parse_transcript({"language": "th", "segments": [
        {"id": "a", "start": 2.0, "end": 5.0}, {"id": "b", "start": 4.0, "end": 7.0}, {"id": "c", "start": 12.0, "end": 13.0}]})
    gaps, _ = find_gaps(t, 20.0, S)
    assert [(g.start, g.end, g.before, g.after) for g in gaps] == [
        (0.0, 1.75, None, "a"), (7.25, 11.75, "b", "c"), (13.25, 20.0, "c", None)]


def test_no_speech_is_one_pause():
    gaps, skipped = find_gaps(parse_transcript({"language": "th", "segments": []}), 9.0, S)
    assert [(g.start, g.end) for g in gaps] == [(0.0, 9.0)] and skipped == []


def test_long_pause_is_split_and_montage_stays_whole():
    t = parse_transcript({"language": "th", "segments": [{"start": 0.0, "end": 1.0}, {"start": 20.0, "end": 21.0}]})
    gaps, _ = find_gaps(t, 21.0, S)
    slots = plan_slots(gaps, _shots([0.0, 21.0]), S)          # 18.5 s pause, no cuts -> 3 pieces under 8 s
    assert len(slots) == 3 and all(s.seconds <= S.max_slot_sec for s in slots)
    montage = _shots([0.0] + [1.5 + 0.5 * k for k in range(37)] + [21.0])   # a cut every 0.5 s across the pause
    slots = plan_slots(gaps, montage, S)
    assert len(slots) == 3 and slots[0].start == pytest.approx(1.25)


def test_settings_from_env():
    s = Settings.from_env({"AD_MARGIN_SEC": "0.4", "AD_FRAMES_PER_SLOT": "5"})
    assert s.margin_sec == 0.4 and s.frames_per_slot == 5 and s.min_pause_sec == 1.2
