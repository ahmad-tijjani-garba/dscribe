"""Replicate (Cog) entry point for the DScribe AD generation service.

Authors: CODIA-Lab-KMUTT. Funder: NBTC (กสทช.).

In:  a signed link to the video (720p MP4) and a signed link to its transcript (dscribe.asr/v1 JSON).
Out: ad.json (dscribe.ad/v1): Thai narration (English alongside) placed in the pauses, every line measured with the
     chosen VachanaTTS voice, so the downstream TTS reads it as given. See docs/contracts/README.md.

CPU only: the vision-language model is called through OpenRouter with the caller's key (a Secret input: never
logged, never stored). The four VachanaTTS voices are built into the image (cog.yaml).
dry_run: stages 1-5 only (download, shots, pauses, frame grids) -> plan.json, with no model calls and no cost.
"""

import sys
import tempfile
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent / "src"))

from cog import BasePredictor, Input, Path, Secret  # noqa: E402

from dscribe_ad.replicate_entry import (DEFAULT_MODEL, DENSITIES, LANGUAGES, VOICE_DIR, VOICES,  # noqa: E402
                                        run_prediction)
from dscribe_ad.tts import VachanaVoice  # noqa: E402


class Predictor(BasePredictor):
    def setup(self) -> None:
        # load the default voice once, so the first prediction does not pay for it; fails early if voices are missing
        VachanaVoice(VOICE_DIR, "th_f_1").seconds("ทดสอบเสียง")

    def predict(
        self,
        video_url: str = Input(description="Signed link to the video (MP4, 720p recommended, 480p minimum)."),
        asr_url: str = Input(description="Signed link to the transcript, dscribe.asr/v1 JSON (VAD + ASR done)."),
        openrouter_api_key: Secret = Input(default=None, description="OpenRouter API key (secret; never stored). "
                                                                     "Not needed for dry_run."),
        languages: str = Input(default="th,en", choices=LANGUAGES,
                               description="Narration languages; the first fills `text`, English goes in `text_en`."),
        density: str = Input(default="standard", choices=DENSITIES, description="How much narration."),
        voice: str = Input(default="th_f_1", choices=VOICES,
                           description="VachanaTTS voice the timing is measured with; the downstream TTS should use the "
                                       "same voice. NBTC 4.1: prefer a voice of the other gender from the main voice."),
        model: str = Input(default=DEFAULT_MODEL, description="OpenRouter vision-language model id."),
        dry_run: bool = Input(default=False, description="Only check the inputs (stages 1-5) and return plan.json; "
                                                         "no model calls, no cost."),
    ) -> Path:
        key = openrouter_api_key.get_secret_value() if openrouter_api_key is not None else ""
        out = run_prediction(video_url, asr_url, tempfile.mkdtemp(prefix="dscribe-"), languages, density, voice,
                             key, model, dry_run)
        return Path(out)
