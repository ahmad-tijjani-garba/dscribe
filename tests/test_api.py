"""The container's HTTP API (api.py). Skipped where FastAPI is not installed; the Docker build workflow runs it."""

import json
import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from dscribe_ad.api import create_app  # noqa: E402
from dscribe_ad.contracts import parse_ad  # noqa: E402

from fake_llm import FakeLLM  # noqa: E402
from test_describe import _answer, clip  # noqa: E402,F401  (fixture)
from test_scheduler import FakeVoice  # noqa: E402

KEY = "sk-or-v1-NOT-A-REAL-KEY"


def _client(tmp_path, data, fake=None, token=""):
    app = create_app(data_dir=data, work_dir=tmp_path / "jobs", token=token,
                     client=fake.client() if fake else None, tts=FakeVoice())
    return TestClient(app)


def _wait(c, job_id, headers=None):
    for _ in range(200):
        st = c.get(f"/v1/jobs/{job_id}", headers=headers or {}).json()
        if st["status"] in ("done", "failed"):
            return st
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_health(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("AD_LLM_API_KEY", raising=False)
    h = _client(tmp_path, tmp_path).get("/health").json()
    assert h["status"] == "ok" and h["rules"].startswith("avdesc-rules") and h["model_key"] is False


def test_dry_run_job_with_local_files_and_inline_transcript(clip, tmp_path):
    video, asr = clip
    c = _client(tmp_path, video.parent)
    r = c.post("/v1/jobs", json={"video_url": video.name, "asr_url": asr.name, "dry_run": True})
    assert r.status_code == 202 and r.json()["status"] in ("queued", "running", "done")
    st = _wait(c, r.json()["id"])
    assert st["status"] == "done" and st["result"].endswith("/result")
    plan = c.get(st["result"]).json()
    assert plan["slots"] and plan["shots"]
    inline = json.loads(asr.read_text(encoding="utf-8"))           # the transcript itself instead of a link
    r = c.post("/v1/describe", json={"video_url": str(video), "asr": inline, "dry_run": True})
    assert r.status_code == 200 and r.json()["slots"]


def test_full_job_with_the_key_in_a_header_never_shows_the_key(clip, tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    video, asr = clip
    fake = FakeLLM([_answer])
    c = _client(tmp_path, video.parent, fake)
    r = c.post("/v1/describe", json={"video_url": video.name, "asr_url": asr.name},
               headers={"X-OpenRouter-Key": KEY})
    assert r.status_code == 200
    ad = parse_ad(r.content)
    assert ad.segments and ad.meta["rules"] and KEY not in r.text
    assert fake.headers[0]["authorization"] == f"Bearer {KEY}"
    jobs = list((tmp_path / "jobs").iterdir())
    assert len(jobs) == 1 and not (jobs[0] / "out" / "work").exists()        # downloads and grids removed
    assert all(KEY not in p.read_text(encoding="utf-8", errors="ignore") for p in jobs[0].rglob("*") if p.is_file())


def test_no_key_is_refused_before_any_work(clip, tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("AD_LLM_API_KEY", raising=False)
    video, asr = clip
    r = _client(tmp_path, video.parent).post("/v1/jobs", json={"video_url": video.name, "asr_url": asr.name})
    assert r.status_code == 400 and "OPENROUTER_API_KEY" in r.json()["detail"]


def test_files_outside_the_data_folder_and_bad_requests_are_refused(clip, tmp_path):
    video, asr = clip
    c = _client(tmp_path, video.parent / "nothing-here")
    r = c.post("/v1/jobs", json={"video_url": str(video), "asr_url": str(asr), "dry_run": True})
    assert r.status_code == 400 and "must be under" in r.json()["detail"]
    c = _client(tmp_path, video.parent)
    r = c.post("/v1/jobs", json={"video_url": video.name, "dry_run": True})           # no transcript
    assert r.status_code == 400
    r = c.post("/v1/jobs", json={"video_url": "../etc/passwd", "asr_url": asr.name, "dry_run": True})
    assert r.status_code == 400
    assert c.get("/v1/jobs/0123456789abcdef").status_code == 404


def test_api_token(clip, tmp_path):
    video, asr = clip
    c = _client(tmp_path, video.parent, token="s3cret")
    body = {"video_url": video.name, "asr_url": asr.name, "dry_run": True}
    assert c.post("/v1/jobs", json=body).status_code == 401
    assert c.post("/v1/jobs", json=body, headers={"Authorization": "Bearer wrong"}).status_code == 401
    r = c.post("/v1/jobs", json=body, headers={"Authorization": "Bearer s3cret"})
    assert r.status_code == 202
    assert _wait(c, r.json()["id"], {"Authorization": "Bearer s3cret"})["status"] == "done"
    assert c.get("/health").status_code == 200                                         # health needs no token


def test_failed_job_reports_a_clear_error(clip, tmp_path):
    video, asr = clip
    c = _client(tmp_path, video.parent)
    r = c.post("/v1/jobs", json={"video_url": video.name, "asr_url": asr.name, "voice": "nobody", "dry_run": True})
    st = _wait(c, r.json()["id"])
    assert st["status"] == "failed" and "voice must be one of" in st["error"]
    assert c.get(f"/v1/jobs/{st['id']}/result").status_code == 409
