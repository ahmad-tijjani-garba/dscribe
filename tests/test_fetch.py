import json

import httpx
import pytest

from dscribe_ad.config import Settings
from dscribe_ad.contracts import ContractError
from dscribe_ad.fetch import FetchError, fetch, fetch_transcript, redact

SIGNED = "https://bucket.s3.ap-southeast-1.amazonaws.com/asr/x.json?X-Amz-Signature=SECRET123&X-Amz-Expires=3600"
ASR = {"schema": "dscribe.asr/v1", "language": "th", "segments": [{"start": 1.0, "end": 2.0, "text": "สวัสดี"}]}


def _client(responses):
    """httpx client whose server answers from `responses` in order (status, body)."""
    seen = []

    def handler(request):
        seen.append(str(request.url))
        status, body = responses[min(len(seen), len(responses)) - 1]
        return httpx.Response(status, content=body)

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def test_redact_drops_the_signature():
    assert redact(SIGNED) == "https://bucket.s3.ap-southeast-1.amazonaws.com/asr/x.json?…"
    assert "SECRET" not in redact(SIGNED)


def test_download_and_parse(tmp_path):
    client, seen = _client([(200, json.dumps(ASR).encode())])
    t = fetch_transcript(SIGNED, tmp_path, Settings(), client)
    assert t.segments[0].text == "สวัสดี" and len(seen) == 1
    assert not list(tmp_path.glob("*.part"))


def test_expired_link_fails_fast_without_leaking_the_signature(tmp_path):
    client, seen = _client([(403, b"denied")])
    with pytest.raises(FetchError) as e:
        fetch(SIGNED, tmp_path / "a.json", 10_000, retries=3, client=client, sleep=lambda s: None)
    assert "expired" in str(e.value) and "SECRET" not in str(e.value) and len(seen) == 1


def test_server_errors_are_retried(tmp_path):
    client, seen = _client([(503, b""), (500, b""), (200, b"ok")])
    out = fetch(SIGNED, tmp_path / "a.bin", 10_000, retries=3, client=client, sleep=lambda s: None)
    assert out.read_bytes() == b"ok" and len(seen) == 3


def test_gives_up_after_the_retries(tmp_path):
    client, seen = _client([(503, b"")])
    with pytest.raises(FetchError, match="after 3 tries"):
        fetch(SIGNED, tmp_path / "a.bin", 10_000, retries=2, client=client, sleep=lambda s: None)
    assert len(seen) == 3 and not (tmp_path / "a.bin").exists()


def test_size_limit(tmp_path):
    client, _ = _client([(200, b"x" * 5000)])
    with pytest.raises(FetchError, match="larger than the limit"):
        fetch(SIGNED, tmp_path / "a.bin", 1000, client=client, sleep=lambda s: None)
    assert not list(tmp_path.iterdir())


def test_local_paths_are_used_as_they_are(tmp_path, contracts_dir):
    src = contracts_dir / "asr_input.example.json"
    t = fetch_transcript(str(src), tmp_path, Settings())
    assert len(t.segments) == 4 and not list(tmp_path.iterdir())
    with pytest.raises(FetchError, match="not found"):
        fetch(tmp_path / "missing.mp4", tmp_path / "x", 10)


def test_wrong_transcript_format_is_a_contract_error(tmp_path):
    client, _ = _client([(200, b'{"segments": []}')])
    with pytest.raises(ContractError, match="language"):
        fetch_transcript(SIGNED, tmp_path, Settings(), client)
