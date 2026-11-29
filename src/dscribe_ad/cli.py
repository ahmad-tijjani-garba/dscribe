"""Command line.

    dscribe-ad plan --video in.mp4 --asr asr.json -o out/      stages 1-5: plan.json + one frame grid per slot
    dscribe-ad write --video in.mp4 --asr asr.json -o out/     stages 1-7: + candidates.json (key in AD_LLM_API_KEY)
    dscribe-ad run --video in.mp4 --asr asr.json -o out/       the whole service: ad.json (dscribe.ad/v2)
    dscribe-ad validate asr.json                              check a transcript against dscribe.asr/v1
    dscribe-ad validate --ad ad.json [--asr asr.json]          check an AD result (and that it never overlaps speech)

The key may also be in OPENROUTER_API_KEY (the container's name). Other options come from the environment as AD_*
settings, e.g. AD_NAMES, AD_DENSITY, AD_VOICE, AD_VLM_MODEL (config.Settings).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from .contracts import ContractError, load_transcript_file, overlaps_speech, parse_ad


def _plan(a) -> int:
    from .service import plan, write_plan

    p = plan(a.video, a.asr, a.out, grids=not a.no_grids)
    out = write_plan(p, Path(a.out) / "plan.json")
    print(f"{len(p.slots)} slots in {len(p.gaps)} pauses ({len(p.skipped_gaps)} skipped), {len(p.shots)} shots, "
          f"{len(p.scenes)} scenes -> {out}")
    for w in p.warnings:
        print("warning:", w)
    return 0


def _write(a) -> int:
    """Stages 1-7. Needs the model key in the environment (AD_LLM_API_KEY); it is never printed."""
    from .config import Settings
    from .service import plan, write_candidates, write_lines, write_plan

    s = Settings.from_env()
    p = plan(a.video, a.asr, a.out, s)
    write_plan(p, Path(a.out) / "plan.json")
    res = write_lines(p, s)
    out = write_candidates(res, Path(a.out) / "candidates.json")
    print(f"{len(res.candidates)} candidate lines for {len(p.slots)} slots, Thai check {res.thai_check}, "
          f"{res.usage.calls} model calls, ${res.usage.cost_usd:.4f} -> {out}")
    for e in res.errors:
        print("error:", e)
    return 0 if not res.errors else 1


def _run(a) -> int:
    """The whole service: dscribe.ad/v2 JSON. Needs AD_LLM_API_KEY and the voice files (AD_VOICE_DIR)."""
    from .config import Settings
    from .service import describe

    s = Settings.from_env()
    ad = describe(a.video, a.asr, a.out, s)
    out = Path(a.out) / "ad.json"
    out.write_text(ad.to_json(indent=1), encoding="utf-8")
    m = ad.meta
    print(f"{len(ad.segments)} AD lines, {len(ad.skipped_gaps)} pauses skipped, Thai check {m['thai_check']}, "
          f"fit {m['tts_fit']}, {m['llm_calls']} model calls, ${m['llm_cost_usd']:.4f}, "
          f"{m['processing_seconds']:.0f} s -> {out}")
    for e in m.get("errors", []):
        print("error:", e)
    return 0


def _validate(a) -> int:
    try:
        t = load_transcript_file(a.asr) if a.asr else None
        if a.ad:
            ad = parse_ad(Path(a.ad).read_bytes())
            bad = overlaps_speech(ad, t) if t else []
            if bad:
                print(f"AD segments overlapping speech: {bad}")
                return 1
            print(f"ok: {len(ad.segments)} AD segments" + (", none over speech" if t else ""))
        elif t:
            print(f"ok: {len(t.segments)} transcript segments, language {t.language}")
        else:
            print("give a transcript and/or --ad")
            return 2
    except ContractError as e:
        print(e)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dscribe-ad")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="stages 1-5: pauses, slots, shots, scenes, frame grids")
    p.add_argument("--video", required=True, help="signed URL or local MP4")
    p.add_argument("--asr", required=True, help="signed URL or local dscribe.asr/v1 JSON")
    p.add_argument("-o", "--out", required=True, help="output folder")
    p.add_argument("--no-grids", action="store_true", help="skip frame extraction")
    p.set_defaults(fn=_plan)
    w = sub.add_parser("write", help="stages 1-7: plan + candidate lines from the model (needs AD_LLM_API_KEY)")
    w.add_argument("--video", required=True)
    w.add_argument("--asr", required=True)
    w.add_argument("-o", "--out", required=True)
    w.set_defaults(fn=_write)
    r = sub.add_parser("run", help="the whole service: ad.json (needs AD_LLM_API_KEY and AD_VOICE_DIR)")
    r.add_argument("--video", required=True)
    r.add_argument("--asr", required=True)
    r.add_argument("-o", "--out", required=True)
    r.set_defaults(fn=_run)
    v = sub.add_parser("validate", help="check a transcript and/or an AD result against the contracts")
    v.add_argument("asr", nargs="?", help="dscribe.asr/v1 JSON")
    v.add_argument("--ad", help="dscribe.ad/v2 JSON")
    v.set_defaults(fn=_validate)
    a = ap.parse_args(argv)
    if not os.environ.get("AD_LLM_API_KEY") and os.environ.get("OPENROUTER_API_KEY"):
        os.environ["AD_LLM_API_KEY"] = os.environ["OPENROUTER_API_KEY"]     # the container's name for the key
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
