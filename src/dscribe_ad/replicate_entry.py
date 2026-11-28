"""What one Replicate prediction does, without depending on Cog (so it can be tested anywhere).

predict.py (Cog) only maps its inputs to `run_prediction`. Output: the path of the JSON file to return:
`ad.json` (dscribe.ad/v2), or with dry_run `plan.json` (stages 1-5 only: no model calls, no cost; for checking a
deployment, links and transcript format).
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Optional

import httpx

from .config import Settings
from .contracts import ContractError
from .fetch import FetchError, redact
from .llm import THINKING, LLMError
from .service import describe, plan, write_plan
from .tts import Voice, VoiceError

LANGUAGES = ["th", "en"]                  # narration language; Thai is the default (2026-11-27)
DENSITIES = ["sparse", "standard", "dense"]
VOICES = ["th_f_1", "th_f_2", "th_m_1", "th_m_2"]
DEFAULT_MODEL = "qwen/qwen3.5-397b-a17b"      # decision 0003
# the model dropdown on Replicate (vision models on OpenRouter, docs/decisions/data snapshot 2026-11-26);
# `custom_model` takes any other OpenRouter id
MODELS = [
    "qwen/qwen3.5-397b-a17b",              # default (decision 0003): most complete Thai AD in the Sintel tests
    "qwen/qwen3.7-plus",                   # closed (Alibaba only); cleanest Thai, cheaper, no on-screen text
    "qwen/qwen3.8-27b",                    # decision 0001; fast and cheap, but misspells Thai
    "qwen/qwen3.5-122b-a10b",              # larger Qwen
    "qwen/qwen3-vl-235b-a22b-instruct",    # largest Qwen vision model; slower
    "qwen/qwen3.6-35b-a3b",
    "qwen/qwen3.6-27b",
    "qwen/qwen3.8-flash",                  # closed (Alibaba only)
    "google/gemma-4-31b-it",               # not Qwen
    "nvidia/nemotron-3.5-super-vl",        # not Qwen; fastest
]
VOICE_DIR = os.environ.get("AD_VOICE_DIR", "/opt/vachana")
log = logging.getLogger("dscribe_ad")


def setup_logging() -> None:
    """Progress lines on stdout, which Replicate shows in the prediction's Logs. The HTTP libraries stay quiet:
    at INFO they would print full request links, signatures included."""
    lg = logging.getLogger("dscribe_ad")
    for h in [h for h in lg.handlers if getattr(h, "dscribe", False)]:     # calling again replaces the handler
        lg.removeHandler(h)
    h = logging.StreamHandler(sys.stdout)
    h.dscribe = True
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"))
    lg.addHandler(h)
    lg.setLevel(logging.INFO)
    lg.propagate = False                        # once only, even if Cog also has a handler on the root logger
    for name in ("httpx", "httpcore", "pyscenedetect", "urllib3"):
        logging.getLogger(name).setLevel(logging.WARNING)


class PredictionError(RuntimeError):
    """A clear message for the caller; never contains the API key or a link's signature."""


def run_prediction(video_url: str, asr_url: str, out_dir: str | Path, languages: str = "th",
                   density: str = "standard", voice: str = "th_f_1", api_key: str = "",
                   model: str = DEFAULT_MODEL, dry_run: bool = False, client: Optional[httpx.Client] = None,
                   tts: Optional[Voice] = None, custom_model: str = "", thinking: str = "off",
                   names: str = "") -> Path:
    if languages not in LANGUAGES:
        raise PredictionError(f"languages must be one of {LANGUAGES}")
    if density not in DENSITIES:
        raise PredictionError(f"density must be one of {DENSITIES}")
    if voice not in VOICES:
        raise PredictionError(f"voice must be one of {VOICES}")
    if thinking not in THINKING:
        raise PredictionError(f"thinking must be one of {list(THINKING)}")
    custom_model = (custom_model or "").strip()
    if custom_model and not re.fullmatch(r"[\w.\-]+/[\w.:\-]+", custom_model):
        raise PredictionError("custom_model must be an OpenRouter model id such as provider/model-name")
    model = custom_model or model or DEFAULT_MODEL
    names = (names or "").strip()
    if len(names) > 4000:
        raise PredictionError("names is too long (at most 4000 characters)")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    s = Settings.from_env(languages=languages, density=density, voice=voice, vlm_model=model, thinking=thinking,
                          llm_api_key=api_key or "", voice_dir=os.environ.get("AD_VOICE_DIR", VOICE_DIR),
                          names=names)
    log.info("start: video %s, transcript %s, languages %s, density %s, voice %s, model %s, thinking %s, names %s%s",
             redact(video_url), redact(asr_url), languages, density, voice, s.vlm_model, s.thinking,
             "given" if names else "none", ", dry run" if dry_run else "")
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
