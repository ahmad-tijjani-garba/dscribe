"""The service, stage by stage (docs/DESIGN.md, section 3).

`plan()`        stages 1-5 (M1): fetch, probe, shots/scenes, pauses/slots, one frame grid per slot.
`write_lines()` stages 6-7 (M2): candidate lines from the model, Thai checked.
`describe()`    stages 1-11 (M3): + lengths measured with VachanaTTS, WWH scheduling, fit check, dscribe.ad/v2.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import httpx

from . import media
from .cast import cast_names, given_names, name_of, nospace
from .config import Settings
from .contracts import (AdResult, AdScene, AdSegment, AdShot, AdSkippedGap, Scene, Shot, SkippedGap, Transcript,
                        TtsInfo, ms)
from .fetch import fetch_transcript, fetch_video
from .llm import LLMClient, LLMConfig, LLMError, Usage
from .looks import name_looks, with_looks
from .pauses import Gap, Slot, find_gaps, plan_slots
from .scheduler import ScheduleResult, WordRate, fit_check, schedule_lines
from .shots import shots_and_scenes
from .tts import VachanaVoice, Voice
from .writer import WriteResult, write

log = logging.getLogger("dscribe_ad")


@dataclass
class Plan:
    video: Path
    transcript: Transcript
    info: media.VideoInfo
    duration: float
    shots: list[Shot]
    scenes: list[Scene]
    gaps: list[Gap]
    skipped_gaps: list[SkippedGap]
    slots: list[Slot]
    grids: dict[str, Path] = field(default_factory=dict)     # slot id -> frame grid JPEG
    warnings: list[str] = field(default_factory=list)
    seconds: dict[str, float] = field(default_factory=dict)  # time per stage

    def to_dict(self) -> dict:
        return {
            "video_id": self.transcript.video_id,
            "language": self.transcript.language,
            "duration": self.duration,
            "video": asdict(self.info),
            "shots": [s.model_dump() for s in self.shots],
            "scenes": [s.model_dump() for s in self.scenes],
            "gaps": [asdict(g) for g in self.gaps],
            "skipped_gaps": [g.model_dump() for g in self.skipped_gaps],
            "slots": [{**asdict(sl), "grid": self.grids[sl.id].name if sl.id in self.grids else None}
                      for sl in self.slots],
            "warnings": self.warnings,
            "seconds": self.seconds,
        }


def plan(video_src: str | Path, asr_src: str | Path, workdir: str | Path, s: Optional[Settings] = None,
         client: Optional[httpx.Client] = None, grids: bool = True) -> Plan:
    """Stages 1-5. `workdir` receives the downloads and the frame grids."""
    s = s or Settings.from_env()
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    secs: dict[str, float] = {}
    warnings: list[str] = []

    t0 = time.perf_counter()
    transcript = fetch_transcript(asr_src, workdir, s, client)                      # 1 fetch
    video = fetch_video(video_src, workdir, s, client)
    secs["fetch"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    info = media.probe(video)                                                       # 2 probe
    duration = info.duration
    if transcript.duration and abs(transcript.duration - duration) > s.duration_tolerance_sec:
        warnings.append(f"transcript duration {transcript.duration:.1f} s differs from the video's {duration:.1f} s; "
                        "using the video's")
    last_speech = max((b for _, b in transcript.speech()), default=0.0)
    if last_speech > duration + s.duration_tolerance_sec:
        warnings.append(f"transcript has speech at {last_speech:.1f} s, after the video ends ({duration:.1f} s)")
    speech_sec = sum(b - a for a, b in transcript.speech())
    if duration > 60 and speech_sec < s.low_speech_share * duration:
        # narration is placed wherever the transcript says nobody speaks: a transcript that missed the dialogue
        # (e.g. under loud music) makes narration talk over people
        warnings.append(f"transcript has only {speech_sec:.0f} s of speech in {duration:.0f} s of video: if the video "
                        "has dialogue, the transcript probably missed it and narration may cover speech")
    secs["probe"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    shots, scenes = shots_and_scenes(video, duration, s.shot_threshold, s.scene_threshold, s.min_scene_sec)   # 3 shots / scenes
    secs["shots"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    gaps, skipped = find_gaps(transcript, duration, s)                              # 4 pauses / slots
    slots = plan_slots(gaps, shots, s)
    secs["pauses"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    grid_paths: dict[str, Path] = {}
    if grids:                                                                       # 5 frames
        intervals = [(sh.start, sh.end) for sh in shots]
        for sl in slots:
            frames = media.extract_frames(video, media.frame_times(sl.window, intervals, s.frames_per_slot),
                                          s.frame_max_side)
            if frames:
                grid_paths[sl.id] = media.make_grid(frames, workdir / "grids" / f"{sl.id}.jpg")
            else:
                warnings.append(f"no frames could be read for slot {sl.id}")
    secs["frames"] = time.perf_counter() - t0

    p = Plan(video, transcript, info, duration, shots, scenes, gaps, skipped, slots, grid_paths, warnings,
             {k: round(v, 3) for k, v in secs.items()})
    log.info("plan: %d shots, %d scenes, %d pauses (%d skipped), %d slots", len(shots), len(scenes), len(gaps),
             len(skipped), len(slots))
    return p


def write_plan(p: Plan, out: str | Path) -> Path:
    out = Path(out)
    out.write_text(json.dumps(p.to_dict(), ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return out


def llm_clients(s: Settings, client: Optional[httpx.Client] = None) -> tuple[LLMClient, LLMClient]:
    """The vision model client and the text client for Thai fixes (the same one unless text_model is set)."""
    extra = tuple(json.loads(s.llm_extra).items()) if s.llm_extra.strip() else ()
    providers = tuple(x.strip() for x in s.llm_providers.split(",") if x.strip())
    cfg = LLMConfig(s.llm_endpoint, s.llm_api_key, s.vlm_model, s.llm_timeout_sec, s.llm_retries, s.max_tokens,
                    s.temperature, s.top_p, s.top_k, s.presence_penalty, extra, s.thinking, providers)
    vlm = LLMClient(cfg, client)
    if not s.text_model or s.text_model == s.vlm_model:
        return vlm, vlm
    return vlm, LLMClient(dataclasses.replace(cfg, model=s.text_model), client)


def narration_languages(s: Settings, t: Transcript) -> list[str]:
    """The narration language (Settings.narration_languages: Thai by default, whatever the transcript says)."""
    return s.narration_languages(t.language)


def write_lines(p: Plan, s: Optional[Settings] = None, client: Optional[httpx.Client] = None) -> WriteResult:
    """Stages 6-7 on a plan: candidate lines for every slot, Thai checked."""
    s = s or Settings.from_env()
    s = dataclasses.replace(s, languages=",".join(narration_languages(s, p.transcript)))
    vlm, text = llm_clients(s, client)
    vlm.check_key()                                         # OpenRouter: fails at once on a rejected or empty key
    limit = s.write_time_limit_sec + s.write_time_per_min_sec * p.duration / 60
    for c in {id(vlm): vlm, id(text): text}.values():
        c.deadline = c.clock() + limit
    t0 = time.perf_counter()
    known, cast_usage, cast_error = known_names(p, s, text)                   # 6a names
    looks: dict[str, str] = {}
    if s.name_looks and known:                                                  # 6b how they look
        looks, looks_usage, looks_errors = name_looks(p.transcript, known, p.video, s, vlm, p.video.parent)
        cast_usage.add(looks_usage)
        cast_error = "; ".join(x for x in [cast_error, *looks_errors] if x)
        known = with_looks(known, looks)
        log.info("names: looks for %d of %d: %s", len(looks), len(known),
                 "; ".join(f"{n} = {v}" for n, v in looks.items()) or "none")
    log.info("write: %d slots, up to %d per call, %d calls at a time, model %s, time limit %.0f s", len(p.slots),
             s.slots_per_call, max(1, s.write_parallel), s.vlm_model, limit)
    res = write(p.slots, p.grids, p.transcript, s, vlm, text, scene_starts=[sc.start for sc in p.scenes],
                known_names=known)
    res.usage.add(cast_usage)
    res.names["looks"] = looks
    if cast_error:
        res.errors.append(cast_error)
    if res.names["rejected"]:
        log.info("names rejected (not in the dialogue or given): %s", ", ".join(res.names["rejected"]))
    p.seconds["write"] = round(time.perf_counter() - t0, 3)
    log.info("write: %d candidates, %d slots skipped, Thai check %s, %d calls, $%.4f", len(res.candidates),
             len(res.skipped), res.thai_check, res.usage.calls, res.usage.cost_usd)
    return res


def known_names(p: Plan, s: Settings, llm: LLMClient) -> tuple[list[str], Usage, str]:
    """Names the writer may use: the given ones (`names`) first, then the cast pass's (spoken in the dialogue).
    A failed cast pass is not fatal: writing goes on with the given names only."""
    given = given_names(s.names)
    found, usage, error = [], Usage(), ""
    if s.cast_pass and any(seg.text and seg.text.strip() for seg in p.transcript.segments):
        try:
            found, usage = cast_names(p.transcript, s, llm, given)
        except LLMError as e:
            error = f"cast pass: {e}"
            log.warning("cast pass failed (%s); writing with the given names only", e)
    have = {nospace(name_of(g)) for g in given}
    # given names are marked, so the writer prefers them over a similar-sounding name heard in the dialogue
    known = [f"{g} (given)" for g in given] + [f for f in found if nospace(name_of(f)) not in have]
    log.info("names: %d given, %d from the dialogue: %s", len(given), len(known) - len(given),
             ", ".join(name_of(k) for k in known) or "none")
    return known, usage, error


PRIORITY = {3: "high", 2: "medium", 1: "low"}
RULES_VERSION = "avdesc-rules+wwh+nbtc-2026-12-05"     # 12-05: a wording still talking about the video after the
                                                        # fix rounds is removed (line dropped if none is left);
                                                        # 12-04: facing the camera in any wording, a close-up
                                                        # label left at the start of a line;
                                                        # 11-26b: foreign words translated, only names spelt (3.9);
                                                        # 11-28: low-angle and screen-blur words, fuller long pauses;
                                                        # 11-28b: ฉากใหม่, facing the camera, made-up names checked;
                                                        # 11-28c: ฉากเปลี่ยน / ฉากเปิดเรื่อง, มุมใกล้, สคูล
                                                        # 11-28d: same checks (prompt change only);
                                                        # 11-28e: more plot words filtered from notes;
                                                        # 11-29: same checks; run 3's naming restored
PROMPT_VERSION = "2026-12-04"                          # 12-04: each grid labelled with its slot, right before it
                                                        # (lines described a neighbouring slot's picture);
                                                        # 11-28: actors vs characters, target length in slots of 3 s+;
                                                        # 11-28b: known names from the cast pass, no "new scene";
                                                        # 11-28c: cast notes without plot, given names preferred;
                                                        # 11-28d: names heard nearby, first-heard times, a name
                                                        # only with a clue (pilot run 4: names on the wrong people);
                                                        # 11-28e: looks from the frames when a name is spoken;
                                                        # 11-29: back to run 3's naming (cast notes as in d84ef07,
                                                        # run 3's rule 5 / 7), looks and names-nearby off; the later
                                                        # leak checks (scene labels, มุมใกล้, สคูล) and `names` kept


def describe(video_src: str | Path, asr_src: str | Path, workdir: str | Path, s: Optional[Settings] = None,
             client: Optional[httpx.Client] = None, voice: Optional[Voice] = None) -> AdResult:
    """The whole service, stages 1-11: video + transcript in, dscribe.ad/v2 out."""
    s = s or Settings.from_env()
    t_start = time.perf_counter()
    p = plan(video_src, asr_src, workdir, s, client)                                  # 1-5
    languages = narration_languages(s, p.transcript)
    primary = languages[0]
    s = dataclasses.replace(s, languages=",".join(languages))
    w = write_lines(p, s, client)                                                     # 6-7
    t0 = time.perf_counter()
    if primary == "th":
        voice = voice or VachanaVoice(s.voice_dir, s.voice, s.noise_scale, s.noise_w_scale, s.tts_threads)
    else:
        voice = voice or WordRate(s.en_words_per_sec)
    sched = schedule_lines(w.candidates, p.slots, p.gaps, voice, s, primary)          # 8-9
    sched = fit_check(sched, p.gaps, voice, s)                                        # 10
    p.seconds["timing"] = round(time.perf_counter() - t0, 3)
    n = getattr(voice, "synthesised", 0)
    log.info("timing: %d lines placed, fit %s, %.1f s (%d clips synthesised, %.2f s each)", len(sched.choices),
             sched.fit, p.seconds["timing"], n, getattr(voice, "synth_seconds", 0.0) / n if n else 0.0)
    result = build_result(p, w, sched, s, languages, voice)                           # 11
    result.meta["processing_seconds"] = round(time.perf_counter() - t_start, 3)
    log.info("done: %d AD lines in %.1f s (stages %s)", len(result.segments), result.meta["processing_seconds"],
             p.seconds)
    return AdResult.model_validate(result.model_dump(by_alias=True))                  # validated before return


def build_result(p: Plan, w: WriteResult, sched: ScheduleResult, s: Settings, languages: list[str],
                 voice: Voice) -> AdResult:
    by_slot = {sl.id: sl for sl in p.slots}
    segments = []
    for k, c in enumerate(sorted(sched.choices, key=lambda c: c.start), 1):
        sl = by_slot[c.slot_id]
        start, end = ms(c.start), ms(c.limit)                                     # milliseconds (v2)
        segments.append(AdSegment(
            id=k, start=start, end=end, max_seconds=round((end - start) / 1000, 3), text=c.text,
            speed=round(c.speed, 3), tts_seconds=c.seconds, priority=PRIORITY.get(c.importance, "low"),
            shot_ids=sl.shot_ids))

    # pauses that got no line, with the most telling reason among their slots
    narrated = {c.gap for c in sched.choices}
    reason_of = {**w.skipped, **{sid: "does_not_fit" for sid in sched.does_not_fit}}
    skipped = list(p.skipped_gaps)
    for gi, g in enumerate(p.gaps):
        if gi in narrated:
            continue
        reasons = {reason_of.get(sl.id, "no_line") for sl in p.slots if sl.gap == gi}
        reason = next((r for r in ("model_error", "thai_check_failed", "does_not_fit") if r in reasons), "no_line")
        skipped.append(SkippedGap(start=g.raw[0], end=g.raw[1], reason=reason))
    skipped.sort(key=lambda x: x.start)
    skipped_out = [AdSkippedGap(start=ms(x.start), end=ms(x.end), reason=x.reason) for x in skipped]
    shots_out = [AdShot(id=x.id, start=ms(x.start), end=ms(x.end)) for x in p.shots]
    scenes_out = [AdScene(id=x.id, start=ms(x.start), end=ms(x.end), shot_ids=x.shot_ids) for x in p.scenes]

    is_vachana = isinstance(voice, VachanaVoice)
    tts = TtsInfo(engine="pythaitts/vachana" if is_vachana else "estimate",
                  engine_version="vachanatts 0.0.7" if is_vachana else None, voice=voice.name,
                  noise_scale=s.noise_scale, noise_w_scale=s.noise_w_scale, max_speed=s.max_speed)
    meta = {
        "model": s.vlm_model, "thinking": s.thinking, "rules": RULES_VERSION, "prompt_version": PROMPT_VERSION,
        "thai_check": w.thai_check, "nbtc_flags": w.nbtc, "tts_fit": sched.fit, "names": w.names,
        "lines": {"candidates": len(w.candidates), "not_chosen": len(sched.not_chosen),
                  "density_dropped": len(sched.density_dropped), "repeat_dropped": len(sched.repeat_dropped),
                  "read": len(segments)},
        "llm_calls": w.usage.calls, "llm_input_tokens": w.usage.input_tokens,
        "llm_output_tokens": w.usage.output_tokens, "llm_cost_usd": round(w.usage.cost_usd, 6),
        "stage_seconds": p.seconds, "errors": w.errors, "warnings": p.warnings,
    }
    return AdResult(video_id=p.transcript.video_id, language=languages[0], languages=languages, duration=p.duration,
                    tts=tts, segments=segments, skipped_gaps=skipped_out, shots=shots_out, scenes=scenes_out,
                    meta=meta)


def write_candidates(res: WriteResult, out: str | Path) -> Path:
    out = Path(out)
    body = {"candidates": [asdict(c) for c in res.candidates.values()], "skipped": res.skipped,
            "thai_check": res.thai_check, "nbtc_flags": res.nbtc, "usage": asdict(res.usage), "errors": res.errors,
            "characters": res.characters, "names": res.names}
    out.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
    return out
