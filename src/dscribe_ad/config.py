"""Service settings. Every field can be overridden from the environment as AD_<FIELD_NAME> (e.g. AD_MARGIN_SEC=0.3)."""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class Settings:
    # pauses (stage 4)
    margin_sec: float = 0.25          # kept clear of speech on each side of a pause
    min_pause_sec: float = 1.2        # shorter pauses are skipped (listed in skipped_gaps)
    max_slot_sec: float = 8.0         # longer pieces are split into several slots
    breath_sec: float = 0.3           # silence between two slots in one pause
    lookback_sec: float = 4.0         # the first slot of a pause may describe what happened this long before it
    join_speech_sec: float = 0.0      # speech closer than this is treated as one run
    # shots / scenes (stage 3)
    shot_threshold: float = 27.0      # PySceneDetect ContentDetector, per shot
    scene_threshold: float = 55.0     # coarser pass whose cuts start a new scene
    min_scene_sec: float = 8.0        # a scene lasts at least this long (45 with no minimum gave 39 scenes from 41 shots)
    # frames (stage 5)
    frames_per_slot: int = 3
    frame_max_side: int = 512
    # downloads (stage 1)
    max_video_bytes: int = 2_000_000_000
    max_asr_bytes: int = 20_000_000
    download_retries: int = 3
    download_timeout_sec: float = 60.0
    # transcript vs video length
    duration_tolerance_sec: float = 2.0
    low_speech_share: float = 0.05                          # warn when speech covers less than this share of the video
    # model (stage 6): any OpenAI-compatible endpoint; OpenRouter by default
    llm_endpoint: str = "https://openrouter.ai/api/v1"
    llm_api_key: str = field(default="", repr=False)       # never printed
    vlm_model: str = "qwen/qwen3.5-397b-a17b"               # decision 0003 (was qwen/qwen3.8-27b, decision 0001)
    text_model: str = ""                                    # Thai fixes; empty = same as vlm_model
    slots_per_call: int = 15
    llm_timeout_sec: float = 120.0                          # hard limit per model call (wall clock, keep-alives included)
    llm_retries: int = 3
    write_time_limit_sec: float = 600.0                     # all model calls of one run together: this much plus
    write_time_per_min_sec: float = 60.0                    # this much per minute of video; then pauses left are
                                                            # marked model_error and the run returns what it has
    max_tokens: int = 6000
    # sampling: the model card suggests temperature 0.7 and presence_penalty 1.5 for non-thinking mode. For Thai we
    # use 0.4 and 0: on Replicate (2026-11-26), with 0.7 / 1.0, lines had misspellings (เปลี่น, ท่ี, นั่่ง) and
    # each run described the same video differently. A presence penalty pushes the model away from Thai characters
    # and word pieces it has already written, which suits English text better than Thai.
    temperature: float = 0.4
    top_p: float = 0.8
    top_k: int = 20
    presence_penalty: float = 0.0
    thinking: str = "off"                                   # off | low | on. Off is fastest and cheapest; models
                                                            # that require thinking (Gemini 3.8 Flash) need low or on
    llm_extra: str = ""                                     # JSON object added to every request, e.g. for Ollama
                                                            # '{"reasoning_effort": "none"}' (turns thinking off)
    llm_providers: str = "parasail"                         # OpenRouter: try these providers first (comma list), then
                                                            # any other; empty = OpenRouter's fastest by throughput.
                                                            # In the Thai drama pilot, "fastest" still sent one run to
                                                            # StreamLake (29-37 s per batch; Parasail 11-22 s)
    write_parallel: int = 3                                 # model calls in flight at once while writing (waves:
                                                            # each wave sees the names and lines of earlier waves)
    cast_pass: bool = True                                  # one text-only call first: names spoken in the dialogue
    cast_max_chars: int = 60000                             # transcript text sent to the cast pass
    names: str = ""                                         # character names given by the producer, "name: who; ..."
    # off since 2026-11-29 (the user's choice: back to pilot run 3's naming, the most accurate; runs 5-6 with these
    # on named fewer people or put names on the wrong people)
    names_near_sec: float = 0.0                             # > 0: names spoken this close to a batch's slots are listed
    name_looks: bool = False                                # look up how each known name looks (looks.py)
    looks_max_names: int = 12                               # at most this many names are looked up
    looks_moments: int = 3                                  # moments the name is spoken, 2 frames each
    looks_per_call: int = 6                                 # names (one grid each) per model call
    # writing (stages 6-7)
    density: str = "standard"                               # sparse | standard | dense
    languages: str = "th"                                   # narration language: Thai (2026-11-27); en possible
    thai_retries: int = 3
    thai_chars_per_sec: float = 15.0                        # Thai narration rate, only to guide the model. Was 11;
                                                            # VachanaTTS th_f_1 reads 15.5-15.9 characters/s (median,
                                                            # Thai drama pilot 2026-11-28), so 11 asked for lines that
                                                            # filled only about 70% of a slot
    fill_from_sec: float = 3.0                              # slots this long or longer get a target length:
    fill_share: float = 0.7                                 # th_full should reach this share of the limit (the pilot
                                                            # used 30-45% of pauses over 6 s; professional narrators
                                                            # spoke 1.2-1.9x as long as dscribe)
    en_words_per_sec: float = 2.5
    # timing (stages 8-10): our own VachanaTTS measures every Thai line
    voice: str = "th_f_1"                                   # th_f_1 | th_f_2 | th_m_1 | th_m_2
    voice_dir: str = "/opt/vachana"                         # holds voices/<voice>.onnx and voices/speaker_config.json
    noise_scale: float = 0.667
    noise_w_scale: float = 0.0                              # 0 = no random variation in timing (repeatable lengths)
    max_speed: float = 1.15                                 # largest speed-up offered to the scheduler
    wwh_delta_sec: float = 10.0                             # a line's middle stays within this of its event's middle
    wwh_centre: bool = True                                 # move lines towards their event within their pause
    max_lines_per_min: str = "sparse:3,standard:10,dense:16" # density cap per 60 s window (standard was 6 until the
                                                            # first LANTA run left long silent stretches nearly empty)
    fit_tolerance_sec: float = 0.05
    repeat_similarity: float = 0.8                          # a line sharing this share of its character pairs with
    repeat_window_sec: float = 60.0                         # a line read up to this long before is dropped (0 = off).
                                                            # Was 20; in the Thai drama pilot near-repeats came ~27 s apart
    tts_threads: int = 0                                    # voice threads; 0 = as many CPUs as the container may use

    def narration_languages(self, transcript_language: str | None = None) -> list[str]:
        """The narration language: the `languages` setting (Thai by default). The transcript's own `language` is not
        used to choose it (decided 2026-11-27)."""
        langs = [x.strip() for x in self.languages.split(",") if x.strip() in ("th", "en")]
        return langs[:1] or ["th"]

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, **overrides) -> "Settings":
        env = os.environ if env is None else env
        values = {}
        for f in dataclasses.fields(cls):
            raw = env.get(f"AD_{f.name.upper()}")
            if raw is not None:
                if isinstance(f.default, bool):
                    values[f.name] = raw.strip().lower() in ("1", "true", "yes", "on")
                elif isinstance(f.default, str):
                    values[f.name] = raw
                else:
                    values[f.name] = type(f.default)(raw)
        values.update(overrides)
        return cls(**values)

    def lines_per_min(self) -> float:
        caps = dict(p.split(":") for p in self.max_lines_per_min.split(",") if ":" in p)
        return float(caps.get(self.density, caps.get("standard", 6)))
