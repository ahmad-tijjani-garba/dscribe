"""Command line.

    dscribe-ad plan --video in.mp4 --asr asr.json -o out/      stages 1-5: plan.json + one frame grid per slot
    dscribe-ad validate asr.json                              check a transcript against dscribe.asr/v1
    dscribe-ad validate --ad ad.json [--asr asr.json]          check an AD result (and that it never overlaps speech)
"""

from __future__ import annotations

import argparse
import logging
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
    v = sub.add_parser("validate", help="check a transcript and/or an AD result against the contracts")
    v.add_argument("asr", nargs="?", help="dscribe.asr/v1 JSON")
    v.add_argument("--ad", help="dscribe.ad/v1 JSON")
    v.set_defaults(fn=_validate)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
