"""HTTP API for running DScribe in a container (Docker). Authors: CODIA-Lab-KMUTT. Funder: NECTEC-A-MED.

The same service as on Replicate (`replicate_entry.run_prediction`), behind a small JSON API:

    GET  /health                    ready, version, rules, voices found
    POST /v1/jobs                   start a job -> 202 {"id", "status"}   (a 30-min episode takes about 7 min)
    GET  /v1/jobs/{id}              status: queued | running | done | failed (+ error, timings)
    GET  /v1/jobs/{id}/result       the dscribe.ad/v2 JSON (plan.json for dry_run) once done
    POST /v1/describe               the same as a job, but waits and returns the result (short clips, tests)

Request body (JSON): `video_url` and `asr_url` (signed https links, or paths under DSCRIBE_DATA_DIR, e.g. a mounted
/data), or `asr` (the dscribe.asr/v1 object itself) instead of `asr_url`; optional `languages`, `density`, `voice`,
`model`, `custom_model`, `thinking`, `names`, `dry_run`, with the same meaning and defaults as on Replicate.

Settings (environment):
- OPENROUTER_API_KEY   the model key; a request may send its own in the X-OpenRouter-Key header instead. Never
                       logged, never stored with a job, never returned.
- DSCRIBE_API_TOKEN    if set, every call except /health needs "Authorization: Bearer <token>".
- DSCRIBE_DATA_DIR     the only folder local input paths may come from (default /data).
- DSCRIBE_WORK_DIR     job folders (default /tmp/dscribe-jobs); DSCRIBE_WORKERS jobs at a time (default 1: each job
                       already uses all the CPUs it may for the voice); DSCRIBE_KEEP_JOBS kept in memory (default 50).
- AD_* settings of the service (config.Settings) apply as well, e.g. AD_LLM_PROVIDERS, AD_VOICE_DIR.
Jobs live in memory: a restart forgets them (their folders stay until the container is removed).
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import __version__
from .fetch import is_url
from .replicate_entry import DEFAULT_MODEL, VOICE_DIR, PredictionError, run_prediction, setup_logging
from .service import PROMPT_VERSION, RULES_VERSION
from .tts import Voice

log = logging.getLogger("dscribe_ad.api")


class DescribeRequest(BaseModel):
    video_url: str = Field(..., min_length=1, max_length=4000)
    asr_url: Optional[str] = Field(None, max_length=4000)
    asr: Optional[dict[str, Any]] = None
    languages: str = "th"
    density: str = "standard"
    voice: str = "th_f_1"
    model: str = DEFAULT_MODEL
    custom_model: str = ""
    thinking: str = "off"
    names: str = Field("", max_length=4000)
    dry_run: bool = False


@dataclass
class Job:
    id: str
    status: str = "queued"                  # queued | running | done | failed
    created: float = field(default_factory=time.time)
    started: Optional[float] = None
    finished: Optional[float] = None
    error: str = ""
    result: Optional[Path] = None
    dry_run: bool = False

    def public(self) -> dict:
        out = {"id": self.id, "status": self.status, "dry_run": self.dry_run,
               "created": _iso(self.created), "started": _iso(self.started), "finished": _iso(self.finished)}
        if self.started and self.finished:
            out["seconds"] = round(self.finished - self.started, 1)
        if self.error:
            out["error"] = self.error
        if self.status == "done":
            out["result"] = f"/v1/jobs/{self.id}/result"
        return out


def _iso(t: Optional[float]) -> Optional[str]:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t)) if t else None


def create_app(data_dir: Optional[str | Path] = None, work_dir: Optional[str | Path] = None,
               workers: Optional[int] = None, token: Optional[str] = None, keep_jobs: Optional[int] = None,
               client: Optional[httpx.Client] = None, tts: Optional[Voice] = None) -> FastAPI:
    """The API. Arguments default to the environment; `client` and `tts` are for tests (fake model, fake voice)."""
    data = Path(data_dir or os.environ.get("DSCRIBE_DATA_DIR", "/data")).resolve()
    work = Path(work_dir or os.environ.get("DSCRIBE_WORK_DIR", "/tmp/dscribe-jobs"))
    work.mkdir(parents=True, exist_ok=True)
    api_token = token if token is not None else os.environ.get("DSCRIBE_API_TOKEN", "")
    keep = keep_jobs or int(os.environ.get("DSCRIBE_KEEP_JOBS", "50"))
    pool = ThreadPoolExecutor(max_workers=max(1, workers or int(os.environ.get("DSCRIBE_WORKERS", "1"))))
    jobs: dict[str, Job] = {}
    lock = threading.Lock()
    setup_logging()

    app = FastAPI(title="DScribe AD", version=__version__,
                  description="Thai audio description for video: video + transcript in, timed narration out.")

    def auth(authorization: str = Header("")) -> None:
        if api_token and not secrets.compare_digest(authorization.encode(), f"Bearer {api_token}".encode()):
            raise HTTPException(401, "missing or wrong API token")

    def source(value: str, what: str) -> str:
        """A link, or a path inside the data folder (no reading other files of the container)."""
        if is_url(value):
            return value
        p = Path(value)
        p = (p if p.is_absolute() else data / p).resolve()
        if data != p and data not in p.parents:
            raise HTTPException(400, f"{what}: local files must be under {data}")
        if not p.is_file():
            raise HTTPException(400, f"{what}: file not found under {data}")
        return str(p)

    def prepare(req: DescribeRequest) -> tuple[Job, dict]:
        if bool(req.asr_url) == bool(req.asr):
            raise HTTPException(400, "give the transcript as asr_url or as asr (not both)")
        video = source(req.video_url, "video_url")
        asr_src = source(req.asr_url, "asr_url") if req.asr_url else ""
        job = Job(id=secrets.token_hex(8), dry_run=req.dry_run)
        folder = work / job.id
        folder.mkdir(parents=True)
        if req.asr is not None:                 # the transcript itself, sent in the request
            asr = folder / "asr.json"
            asr.write_text(json.dumps(req.asr, ensure_ascii=False), encoding="utf-8")
            asr_src = str(asr)
        args = dict(video_url=video, asr_url=asr_src, out_dir=folder / "out", languages=req.languages,
                    density=req.density, voice=req.voice, model=req.model, dry_run=req.dry_run,
                    custom_model=req.custom_model, thinking=req.thinking, names=req.names)
        return job, args

    def run(job: Job, args: dict, key: str) -> None:
        job.status, job.started = "running", time.time()
        log.info("job %s: running", job.id)
        try:
            job.result = run_prediction(**args, api_key=key, client=client, tts=tts)
            job.status = "done"
        except PredictionError as e:
            job.status, job.error = "failed", str(e)
        except Exception as e:                  # never let a job die silently; no key or link in the message
            job.status, job.error = "failed", f"internal error: {type(e).__name__}"
            log.exception("job %s failed", job.id)
        finally:
            job.finished = time.time()
            log.info("job %s: %s in %.1f s", job.id, job.status, job.finished - job.started)
            shutil.rmtree(Path(args["out_dir"]) / "work", ignore_errors=True)    # downloads and frame grids

    def remember(job: Job) -> None:
        with lock:
            jobs[job.id] = job
            done = [j for j in jobs.values() if j.status in ("done", "failed")]
            for old in sorted(done, key=lambda j: j.created)[: max(0, len(jobs) - keep)]:
                jobs.pop(old.id, None)
                shutil.rmtree(work / old.id, ignore_errors=True)

    def model_key(header_key: str) -> str:
        key = header_key or os.environ.get("OPENROUTER_API_KEY", "") or os.environ.get("AD_LLM_API_KEY", "")
        return key.strip()

    def get(job_id: str) -> Job:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "no such job (jobs are kept in memory and forgotten on restart)")
        return job

    @app.get("/health")
    def health() -> dict:
        voices = sorted(p.stem for p in Path(os.environ.get("AD_VOICE_DIR", VOICE_DIR), "voices").glob("*.onnx"))
        with lock:
            busy = sum(j.status in ("queued", "running") for j in jobs.values())
        return {"status": "ok", "version": __version__, "rules": RULES_VERSION, "prompt": PROMPT_VERSION,
                "voices": voices, "model_key": bool(model_key("")), "jobs_waiting_or_running": busy}

    @app.post("/v1/jobs", status_code=202, dependencies=[Depends(auth)])
    def start(req: DescribeRequest, x_openrouter_key: str = Header("")) -> dict:
        job, args = prepare(req)
        key = model_key(x_openrouter_key)
        if not key and not req.dry_run:
            raise HTTPException(400, "no model key: set OPENROUTER_API_KEY in the container or send X-OpenRouter-Key")
        remember(job)
        pool.submit(run, job, args, key)
        return job.public()

    @app.get("/v1/jobs/{job_id}", dependencies=[Depends(auth)])
    def status(job_id: str) -> dict:
        return get(job_id).public()

    @app.get("/v1/jobs/{job_id}/result", dependencies=[Depends(auth)])
    def result(job_id: str):
        job = get(job_id)
        if job.status == "failed":
            raise HTTPException(409, f"the job failed: {job.error}")
        if job.status != "done" or job.result is None:
            raise HTTPException(409, f"the job is {job.status}; try again later")
        return JSONResponse(json.loads(job.result.read_text(encoding="utf-8")))

    @app.post("/v1/describe", dependencies=[Depends(auth)])
    def describe_now(req: DescribeRequest, x_openrouter_key: str = Header("")):
        job, args = prepare(req)
        key = model_key(x_openrouter_key)
        if not key and not req.dry_run:
            raise HTTPException(400, "no model key: set OPENROUTER_API_KEY in the container or send X-OpenRouter-Key")
        remember(job)
        pool.submit(run, job, args, key).result()
        return result(job.id)

    return app


# no module-level app (importing this module starts nothing): uvicorn runs it with
#   uvicorn --factory dscribe_ad.api:create_app --host 0.0.0.0 --port 8000
