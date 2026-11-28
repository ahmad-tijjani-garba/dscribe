"""Replicate (Cog) entry point for the DScribe AD generation service.

Authors: CODIA-Lab-KMUTT. Funder: NECTEC-A-MED.

In:  a signed link to the video (720p MP4) and a signed link to its transcript (dscribe.asr/v1 JSON).
Out: ad.json (dscribe.ad/v2, times in milliseconds): Thai narration placed in the pauses,
     every Thai line measured with the chosen VachanaTTS voice, so the downstream TTS reads it as given.
     See docs/contracts/README.md.

CPU only: the vision-language model is called through OpenRouter with the caller's key (a Secret input: never
logged, never stored). The four VachanaTTS voices are built into the image (cog.yaml).
dry_run: stages 1-5 only (download, shots, pauses, frame grids) -> plan.json, with no model calls and no cost.
"""

import sys
import tempfile
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent / "src"))

from cog import BasePredictor, Input, Path, Secret  # noqa: E402

from dscribe_ad.replicate_entry import VOICE_DIR, run_prediction, setup_logging  # noqa: E402
from dscribe_ad.tts import VachanaVoice  # noqa: E402

# Cog reads the inputs below without running Python: every choices list, default and description must be one plain
# literal (no names, no joined strings). tests/test_replicate_entry.py checks they match the service's own lists.


class Predictor(BasePredictor):
    def setup(self) -> None:
        setup_logging()                         # progress in the prediction's Logs; never keys or link signatures
        # load the default voice once, so the first prediction does not pay for it; fails early if voices are missing
        VachanaVoice(VOICE_DIR, "th_f_1").seconds("ทดสอบเสียง")

    def predict(
        self,
        video_url: str = Input(description="Signed link to the video (MP4, 720p recommended, 480p minimum)."),
        asr_url: str = Input(description="Signed link to the transcript, dscribe.asr/v1 JSON (VAD + ASR done)."),
        openrouter_api_key: Secret = Input(
            default=None, description="OpenRouter API key (secret; never stored). Not needed for dry_run."),
        languages: str = Input(
            default="th", choices=["th", "en"],
            description="Narration language: Thai (default). English is possible but its timing is only estimated."),
        density: str = Input(
            default="standard", choices=["sparse", "standard", "dense"], description="How much narration."),
        voice: str = Input(
            default="th_f_1", choices=["th_f_1", "th_f_2", "th_m_1", "th_m_2"],
            description="Voice the timing is measured with; the downstream TTS uses it too (NBTC 4.1: other gender)."),
        model: str = Input(
            default="qwen/qwen3.5-397b-a17b",
            choices=["qwen/qwen3.5-397b-a17b", "qwen/qwen3.7-plus", "qwen/qwen3.8-27b", "qwen/qwen3.5-122b-a10b",
                     "qwen/qwen3-vl-235b-a22b-instruct", "qwen/qwen3.6-35b-a3b", "qwen/qwen3.6-27b",
                     "qwen/qwen3.8-flash", "google/gemma-4-31b-it", "nvidia/nemotron-3.5-super-vl"],
            description="Vision-language model on OpenRouter (default: decision 0003); see docs/REPLICATE.md."),
        custom_model: str = Input(
            default="", description="Optional: any other OpenRouter model id; used instead of the dropdown when set."),
        thinking: str = Input(
            default="off", choices=["off", "low", "on"],
            description="Model thinking before answering: off is fastest and cheapest; some models need low or on."),
        names: str = Input(
            default="",
            description="Optional character names, used as given: 'name: who; name: who' (e.g. a cast list)."),
        dry_run: bool = Input(
            default=False,
            description="Only check the inputs (stages 1-5) and return plan.json; no model calls, no cost."),
    ) -> Path:
        key = openrouter_api_key.get_secret_value() if openrouter_api_key is not None else ""
        out = run_prediction(video_url, asr_url, tempfile.mkdtemp(prefix="dscribe-"), languages, density, voice,
                             key, model, dry_run, custom_model=custom_model, thinking=thinking, names=names)
        return Path(out)
