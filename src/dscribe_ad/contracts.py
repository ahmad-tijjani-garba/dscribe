"""The two data formats agreed with DScribe (see docs/contracts/README.md).

dscribe.asr/v1  transcript in (VAD + ASR already done by DScribe): times in seconds
dscribe.ad/v2   timed audio description out, read as given by DScribe's TTS: every `start` / `end` is an integer
                number of milliseconds from the start of the video; `duration`, `max_seconds` and `tts_seconds` stay
                in seconds. v2 (2026-11-27, NECTEC-A-MED's request): milliseconds, no `text_en`, no `between_asr`,
                narration in the transcript's language.

Shot, Scene and SkippedGap (seconds) are the service's own records (plan.json); AdShot, AdScene and AdSkippedGap
(milliseconds) are what the AD output carries. Validation errors name the field that is wrong.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

ASR_SCHEMA = "dscribe.asr/v1"
AD_SCHEMA = "dscribe.ad/v2"
EPS = 1e-6

SegmentId = Union[int, str]
Interval = tuple[float, float]


def ms(seconds: float) -> int:
    """Seconds -> integer milliseconds, as the AD output carries them."""
    return int(round(seconds * 1000))


class ContractError(ValueError):
    """Input that does not follow the agreed format; the message says which field and why."""


# ---------------------------------------------------------------- transcript in


class Word(BaseModel):
    model_config = ConfigDict(extra="allow")
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    word: str

    @model_validator(mode="after")
    def _ordered(self):
        if self.end < self.start:
            raise ValueError(f"word end ({self.end}) is before its start ({self.start})")
        return self


class AsrSegment(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: Optional[SegmentId] = None
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    text: str = ""
    speaker: Optional[str] = None
    words: Optional[list[Word]] = None

    @model_validator(mode="after")
    def _ordered(self):
        if self.end < self.start:
            raise ValueError(f"segment end ({self.end}) is before its start ({self.start})")
        return self

    def speech(self) -> Interval:
        """When speech actually happens: word times are tighter than segment times, which often include silence."""
        if self.words:
            return (min(w.start for w in self.words), max(w.end for w in self.words))
        return (self.start, self.end)


class Transcript(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)
    schema_: str = Field(default=ASR_SCHEMA, alias="schema")
    video_id: Optional[str] = None
    language: str
    duration: Optional[float] = Field(default=None, gt=0)
    segments: list[AsrSegment]

    @field_validator("schema_")
    @classmethod
    def _schema(cls, v: str) -> str:
        if v != ASR_SCHEMA:
            raise ValueError(f"expected schema '{ASR_SCHEMA}', got '{v}'")
        return v

    @model_validator(mode="after")
    def _ids(self):
        # segments without an id are numbered 1..n in time order, so the output can refer to them
        self.segments.sort(key=lambda s: (s.start, s.end))
        for k, seg in enumerate(self.segments, 1):
            if seg.id is None:
                seg.id = k
        return self

    def speech(self) -> list[Interval]:
        return [s.speech() for s in self.segments if s.end > s.start]


def parse_transcript(data: Union[str, bytes, dict]) -> Transcript:
    try:
        obj = json.loads(data) if isinstance(data, (str, bytes)) else data
    except json.JSONDecodeError as e:
        raise ContractError(f"transcript is not valid JSON: {e}") from None
    try:
        return Transcript.model_validate(obj)
    except ValidationError as e:
        raise ContractError(f"transcript does not follow {ASR_SCHEMA}: {_readable(e)}") from None


def load_transcript_file(path: Union[str, Path]) -> Transcript:
    return parse_transcript(Path(path).read_bytes())


# ---------------------------------------------------------------- AD out


class TtsInfo(BaseModel):
    model_config = ConfigDict(extra="allow")
    engine: str = "pythaitts/vachana"
    engine_version: Optional[str] = None
    voice: str = "th_f_1"
    sample_rate: int = 22050
    noise_scale: float = 0.667
    noise_w_scale: float = 0.0
    max_speed: float = Field(default=1.15, ge=1.0)
    timing_decided_by: Literal["ad_service"] = "ad_service"


class AdSegment(BaseModel):
    """Required by DScribe: id, start, end (ms), max_seconds, text. Optional (stored, not used by them):
    speed, tts_seconds, priority, shot_ids."""
    model_config = ConfigDict(extra="allow")
    id: int
    start: int = Field(ge=0)                       # milliseconds
    end: int = Field(ge=0)                         # milliseconds
    max_seconds: float = Field(gt=0)               # (end - start) / 1000
    text: str = Field(min_length=1)                # in the transcript's language
    speed: float = Field(default=1.0, ge=1.0)
    tts_seconds: float = Field(gt=0)
    priority: Literal["high", "medium", "low"] = "medium"
    shot_ids: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def _fits(self):
        if self.end <= self.start:
            raise ValueError(f"end ({self.end} ms) must be after start ({self.start} ms)")
        if abs((self.end - self.start) / 1000 - self.max_seconds) > 0.011:
            raise ValueError(f"max_seconds ({self.max_seconds}) must equal (end - start) / 1000 "
                             f"({(self.end - self.start) / 1000:.3f})")
        if self.tts_seconds > self.max_seconds + 0.011:
            raise ValueError(f"tts_seconds ({self.tts_seconds}) is longer than max_seconds ({self.max_seconds})")
        return self


class SkippedGap(BaseModel):
    start: float
    end: float
    reason: Literal["too_short", "no_line", "thai_check_failed", "does_not_fit", "model_error"]


class Shot(BaseModel):
    id: int
    start: float
    end: float


class Scene(BaseModel):
    id: int
    start: float
    end: float
    shot_ids: list[int]


class AdSkippedGap(BaseModel):
    start: int                                     # milliseconds
    end: int
    reason: Literal["too_short", "no_line", "thai_check_failed", "does_not_fit", "model_error"]


class AdShot(BaseModel):
    id: int
    start: int                                     # milliseconds
    end: int


class AdScene(BaseModel):
    id: int
    start: int                                     # milliseconds
    end: int
    shot_ids: list[int]


class AdResult(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)
    schema_: str = Field(default=AD_SCHEMA, alias="schema")
    video_id: Optional[str] = None
    source_asr_schema: str = ASR_SCHEMA
    language: str = "th"
    languages: list[str] = Field(default_factory=lambda: ["th"])
    duration: float = Field(gt=0)
    tts: TtsInfo = Field(default_factory=TtsInfo)
    segments: list[AdSegment] = Field(default_factory=list)
    skipped_gaps: list[AdSkippedGap] = Field(default_factory=list)
    shots: list[AdShot] = Field(default_factory=list)
    scenes: list[AdScene] = Field(default_factory=list)
    meta: dict = Field(default_factory=dict)

    @field_validator("schema_")
    @classmethod
    def _schema(cls, v: str) -> str:
        if v != AD_SCHEMA:
            raise ValueError(f"expected schema '{AD_SCHEMA}', got '{v}'")
        return v

    @model_validator(mode="after")
    def _consistent(self):
        prev_end = -1
        for seg in sorted(self.segments, key=lambda s: s.start):
            if seg.start < prev_end:
                raise ValueError(f"segment {seg.id} starts before the previous one ends")
            if seg.end / 1000 > self.duration + 0.011:
                raise ValueError(f"segment {seg.id} ends after the video ({self.duration} s)")
            if seg.speed > self.tts.max_speed + EPS:
                raise ValueError(f"segment {seg.id} speed {seg.speed} is above tts.max_speed {self.tts.max_speed}")
            prev_end = seg.end
        return self

    def to_json(self, **kw) -> str:
        return self.model_dump_json(by_alias=True, **kw)


def parse_ad(data: Union[str, bytes, dict]) -> AdResult:
    try:
        obj = json.loads(data) if isinstance(data, (str, bytes)) else data
        return AdResult.model_validate(obj)
    except json.JSONDecodeError as e:
        raise ContractError(f"AD result is not valid JSON: {e}") from None
    except ValidationError as e:
        raise ContractError(f"AD result does not follow {AD_SCHEMA}: {_readable(e)}") from None


def overlaps_speech(ad: AdResult, transcript: Transcript) -> list[int]:
    """Ids of AD segments that overlap speech (should always be empty)."""
    speech = transcript.speech()
    return [s.id for s in ad.segments
            if any(s.start / 1000 < b - EPS and a < s.end / 1000 - EPS for a, b in speech)]


def _readable(e: ValidationError) -> str:
    parts = []
    for err in e.errors()[:5]:
        loc = ".".join(str(x) for x in err["loc"]) or "(top level)"
        parts.append(f"{loc}: {err['msg']}")
    more = len(e.errors()) - 5
    return "; ".join(parts) + (f"; and {more} more" if more > 0 else "")
