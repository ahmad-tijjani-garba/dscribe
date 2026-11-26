"""VachanaTTS: argument checks run everywhere; the real-voice tests run only where the voice files and the
vachanatts package exist (set AD_VOICE_DIR)."""

import importlib.util
import os
from pathlib import Path

import pytest

from dscribe_ad.tts import VachanaVoice, VoiceError

VOICE_DIR = os.environ.get("AD_VOICE_DIR", "/opt/vachana")
HAVE_VOICE = (Path(VOICE_DIR) / "voices" / "th_f_1.onnx").exists() and importlib.util.find_spec("vachanatts")
real = pytest.mark.skipif(not HAVE_VOICE, reason="VachanaTTS voice files or package not available")
LINE = "หญิงสาวในเสื้อกันฝนสีเหลืองนั่งลงตรงข้ามชายสูงวัย"


def test_unknown_voice(tmp_path):
    with pytest.raises(VoiceError, match="unknown voice"):
        VachanaVoice(tmp_path, "en_us_1")


def test_missing_files(tmp_path):
    with pytest.raises(VoiceError, match="missing"):
        VachanaVoice(tmp_path, "th_f_1")


@real
def test_real_voice_lengths_are_repeatable_and_speed_shortens():
    v = VachanaVoice(VOICE_DIR, "th_f_1", noise_w_scale=0.0)
    a = v.seconds(LINE)
    v._cache.clear()
    b = v.seconds(LINE)
    fast = v.seconds(LINE, 1.15)
    print(f"real voice: {a:.3f} s at 1.0x, {fast:.3f} s at 1.15x")
    assert 1.0 < a < 10.0 and a == b                          # noise_w_scale 0: same length every time
    # speed-up shortens, but less than its factor (measured: 1.15x -> about 6% shorter), which is why the
    # scheduler measures every speed instead of dividing by it
    assert 0.8 < fast / a < 1.0


@real
def test_real_voice_example_lines_fit_their_pauses(contracts_dir):
    import json

    ad = json.loads((contracts_dir / "ad_output.example.json").read_text(encoding="utf-8"))
    v = VachanaVoice(VOICE_DIR, "th_f_1")
    for seg in ad["segments"]:
        secs = v.seconds(seg["text"], seg["speed"])
        normal = v.seconds(seg["text"], 1.0)
        print(f"{seg['id']}: {secs:.3f} s measured at {seg['speed']}x ({normal:.3f} s at 1.0x), "
              f"{seg['max_seconds']:.2f} s available")
        assert secs <= seg["max_seconds"] + 0.05
