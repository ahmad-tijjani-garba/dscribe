"""Stage 1: get the video and the transcript.

Inputs are signed S3 links (or local paths, for tests and the CLI). A signed link carries its signature in the query
string, so links are never logged or put in error messages with their query: see `redact`.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlsplit, urlunsplit

import httpx

from .config import Settings
from .contracts import Transcript, parse_transcript

RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504}


class FetchError(RuntimeError):
    """A link that could not be downloaded; the message never contains the link's signature."""


def is_url(src: str) -> bool:
    return urlsplit(str(src)).scheme in ("http", "https")


def redact(url: str) -> str:
    """Link without query or fragment (where signatures live): safe to log."""
    p = urlsplit(str(url))
    return urlunsplit((p.scheme, p.netloc, p.path, "…" if p.query else "", ""))


def fetch(
    src: str | Path,
    dest: Path,
    max_bytes: int,
    retries: int = 3,
    timeout: float = 60.0,
    client: Optional[httpx.Client] = None,
    sleep: Callable[[float], None] = time.sleep,
) -> Path:
    """Download `src` to `dest` (or return `src` itself if it is a local file)."""
    if not is_url(str(src)):
        path = Path(src)
        if not path.is_file():
            raise FetchError(f"file not found: {path}")
        if path.stat().st_size > max_bytes:
            raise FetchError(f"{path.name} is larger than the limit ({max_bytes} bytes)")
        return path

    url, safe = str(src), redact(str(src))
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    own = client is None
    client = client or httpx.Client(timeout=timeout, follow_redirects=True)
    last = ""
    try:
        for attempt in range(retries + 1):
            if attempt:
                sleep(min(2 ** attempt, 20))
            try:
                with client.stream("GET", url) as r:
                    if r.status_code in RETRY_STATUS:
                        last = f"HTTP {r.status_code}"
                        continue
                    if r.status_code in (401, 403):
                        raise FetchError(f"HTTP {r.status_code} for {safe}: the signed link has expired or is not allowed")
                    if r.status_code >= 400:
                        raise FetchError(f"HTTP {r.status_code} for {safe}")
                    size = int(r.headers.get("content-length") or 0)
                    if size > max_bytes:
                        raise FetchError(f"{safe} is {size} bytes, larger than the limit ({max_bytes})")
                    got = 0
                    with open(tmp, "wb") as fh:
                        for chunk in r.iter_bytes(1 << 20):
                            got += len(chunk)
                            if got > max_bytes:
                                raise FetchError(f"{safe} is larger than the limit ({max_bytes} bytes)")
                            fh.write(chunk)
                tmp.replace(dest)
                return dest
            except (httpx.TransportError, httpx.TimeoutException) as e:
                last = type(e).__name__
            finally:
                if tmp.exists():
                    tmp.unlink()
        raise FetchError(f"could not download {safe} after {retries + 1} tries ({last})")
    finally:
        if own:
            client.close()


def fetch_video(src: str | Path, workdir: Path, s: Settings, client: Optional[httpx.Client] = None,
                sleep: Callable[[float], None] = time.sleep) -> Path:
    return fetch(src, workdir / "input.mp4", s.max_video_bytes, s.download_retries, s.download_timeout_sec, client, sleep)


def fetch_transcript(src: str | Path, workdir: Path, s: Settings, client: Optional[httpx.Client] = None,
                     sleep: Callable[[float], None] = time.sleep) -> Transcript:
    path = fetch(src, workdir / "asr.json", s.max_asr_bytes, s.download_retries, s.download_timeout_sec, client, sleep)
    return parse_transcript(path.read_bytes())
