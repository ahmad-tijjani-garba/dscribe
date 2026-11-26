"""What one Replicate prediction does, without depending on Cog (so it can be tested anywhere).

predict.py (Cog) only maps its inputs to `run_prediction`. Output: the path of the JSON file to return:
`ad.json` (dscribe.ad/v1), or with dry_run `plan.json` (stages 1-5 only: no model calls, no cost; for checking a
deployment, links and transcript format).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import httpx

from .config import Settings
from .contracts import ContractError
from .fetch import FetchError
from .llm import LLMError
from .service import describe, plan, write_plan
from .tts import Voice, VoiceError

LANGUAGES = ["th,en", "th", "en"]
DENSITIES = ["sparse", "standard", "dense"]
VOICES = ["th_f_1", "th_f_2", "th_m_1", "th_m_2"]
DEFAULT_MODEL = "qwen/qwen3.8-27b"
VOICE_DIR = os.environ.get("AD_VOICE_DIR", "/opt/vachana")


class PredictionError(RuntimeError):
    """A clear message for the caller; never contains the API key or a link's signature."""


def run_prediction(video_url: str, asr_url: str, out_dir: str | Path, languages: str = "th,en",
                   density: str = "standard", voice: str = "th_f_1", api_key: str = "",
                   model: str = DEFAULT_MODEL, dry_run: bool = False, client: Optional[httpx.Client] = None,
                   tts: Optional[Voice] = None) -> Path:
    if languages not in LANGUAGES:
        raise PredictionError(f"languages must be one of {LANGUAGES}")
    if density not in DENSITIES:
        raise PredictionError(f"density must be one of {DENSITIES}")
    if voice not in VOICES:
        raise PredictionError(f"voice must be one of {VOICES}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    s = Settings.from_env(languages=languages, density=density, voice=voice, vlm_model=model or DEFAULT_MODEL,
                          llm_api_key=api_key or "", voice_dir=os.environ.get("AD_VOICE_DIR", VOICE_DIR))
    try:
        if dry_run:
            p = plan(video_url, asr_url, out_dir / "work", s, client)
            return write_plan(p, out_dir / "plan.json")
        if not api_key:
            raise PredictionError("openrouter_api_key is required (or set dry_run to check the inputs at no cost)")
        ad = describe(video_url, asr_url, out_dir / "work", s, client, tts)
    except (ContractError, FetchError, VoiceError) as e:
        raise PredictionError(str(e)) from None
    except LLMError as e:
        raise PredictionError(f"model: {e}") from None
    out = out_dir / "ad.json"
    out.write_text(ad.to_json(indent=1), encoding="utf-8")
    m = ad.meta
    print(json.dumps({"lines": len(ad.segments), "skipped_pauses": len(ad.skipped_gaps),
                      "thai_check": m.get("thai_check"), "nbtc_flags": {k: m["nbtc_flags"][k] for k in
                                                                        ("checked", "fixed", "flagged")},
                      "tts_fit": m.get("tts_fit"), "llm_cost_usd": m.get("llm_cost_usd"),
                      "seconds": m.get("processing_seconds")}, ensure_ascii=False))
    return out
