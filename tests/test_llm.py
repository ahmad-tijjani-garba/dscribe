import logging

import httpx
import pytest

from dscribe_ad.llm import LLMClient, LLMConfig, LLMError, parse_json_reply

from fake_llm import FakeLLM, completion

KEY = "sk-or-v1-TESTKEY-not-real"
OR = LLMConfig("https://openrouter.ai/api/v1", KEY, "qwen/qwen3.8-27b", retries=2)
VLLM = LLMConfig("http://gpu-box:8000/v1", "", "Qwen/Qwen3.8-27B", retries=2)
SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}


def _client(cfg, fake):
    return LLMClient(cfg, fake.client(), sleep=lambda s: None)


def test_labelled_images_come_right_after_their_label(tmp_path):
    a, b = tmp_path / "a.jpg", tmp_path / "b.jpg"
    a.write_bytes(b"\xff\xd8a")
    b.write_bytes(b"\xff\xd8b")
    fake = FakeLLM([completion({"ok": True})])
    _client(OR, fake).chat_json("sys", "hello", [("image 1 = SLOT s0001", a), ("image 2 = SLOT s0002", b)], SCHEMA)
    content = fake.requests[0]["messages"][1]["content"]
    assert [c["type"] for c in content] == ["text", "text", "image_url", "text", "image_url"]
    assert content[0]["text"] == "hello" and content[1]["text"] == "image 1 = SLOT s0001"
    assert content[3]["text"] == "image 2 = SLOT s0002"


def test_openrouter_request_shape(tmp_path):
    img = tmp_path / "g.jpg"
    img.write_bytes(b"\xff\xd8fakejpeg")
    fake = FakeLLM([completion({"ok": True})])
    out, usage = _client(OR, fake).chat_json("sys", "hello", [img], SCHEMA, "t")
    body, headers = fake.requests[0], fake.headers[0]
    assert out == {"ok": True} and usage.calls == 1 and usage.cost_usd == pytest.approx(0.0001)
    assert body["model"] == "qwen/qwen3.8-27b"
    assert body["response_format"]["json_schema"]["schema"] == SCHEMA and body["response_format"]["json_schema"]["strict"]
    assert body["reasoning"] == {"enabled": False}                       # thinking off
    assert body["provider"]["data_collection"] == "deny"                 # no data-storing providers
    assert body["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert headers["authorization"] == f"Bearer {KEY}"
    assert (body["temperature"], body["top_p"], body["top_k"], body["presence_penalty"]) == (0.4, 0.8, 20, 0.0)


def test_vllm_request_has_no_openrouter_fields():
    fake = FakeLLM([completion({"ok": True})])
    _client(VLLM, fake).chat_json("sys", "hi", None, SCHEMA)
    body = fake.requests[0]
    assert "provider" not in body and "reasoning" not in body
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "authorization" not in fake.headers[0]


def test_extra_body_fields_for_ollama():
    from dscribe_ad.config import Settings
    from dscribe_ad.service import llm_clients

    s = Settings(llm_endpoint="http://127.0.0.1:11434/v1", vlm_model="qwen3.8:27b-q8_0",
                 llm_extra='{"reasoning_effort": "none"}')
    vlm, _ = llm_clients(s)
    fake = FakeLLM([completion({"ok": True})])
    LLMClient(vlm.cfg, fake.client(), sleep=lambda x: None).chat_json("s", "t", None, SCHEMA)
    assert fake.requests[0]["reasoning_effort"] == "none" and fake.requests[0]["model"] == "qwen3.8:27b-q8_0"


def test_retries_then_succeeds():
    fake = FakeLLM([(429, {"error": {"message": "slow down"}}), (503, {}), completion({"ok": True})])
    out, usage = _client(OR, fake).chat_json("s", "t", None, SCHEMA)
    assert out == {"ok": True} and len(fake.requests) == 3


def test_rejected_key_fails_fast_and_never_shows_the_key():
    fake = FakeLLM([(401, {"error": {"message": "bad key " + KEY}})])
    with pytest.raises(LLMError) as e:
        _client(OR, fake).chat_json("s", "t", None, SCHEMA)
    assert "rejected" in str(e.value) and KEY not in str(e.value) and len(fake.requests) == 1
    assert KEY not in repr(OR)


def test_missing_key_for_openrouter():
    with pytest.raises(LLMError, match="no API key"):
        LLMClient(LLMConfig("https://openrouter.ai/api/v1", "", "m"))


def test_invalid_json_is_asked_again_once():
    fake = FakeLLM([completion("Sure! here it is"), completion({"ok": True})])
    out, usage = _client(OR, fake).chat_json("s", "t", None, SCHEMA)
    assert out == {"ok": True} and usage.calls == 2
    assert fake.requests[1]["messages"][-1]["role"] == "user" and "JSON" in fake.requests[1]["messages"][-1]["content"]


def test_invalid_json_twice_is_an_error():
    fake = FakeLLM([completion("nope")])
    with pytest.raises(LLMError, match="not valid JSON"):
        _client(OR, fake).chat_json("s", "t", None, SCHEMA)


def test_cut_off_reply_is_marked_truncated():
    fake = FakeLLM([completion('{"ok": tr', finish="length")])
    with pytest.raises(LLMError) as e:
        _client(OR, fake).chat_json("s", "t", None, SCHEMA)
    assert e.value.truncated


def test_gives_up_after_retries():
    fake = FakeLLM([(500, {})])
    with pytest.raises(LLMError, match="after 3 tries"):
        _client(OR, fake).chat_json("s", "t", None, SCHEMA)


def test_parse_strips_thinking_and_fences():
    assert parse_json_reply('<think>hmm</think>\n```json\n{"a": 1}\n```') == {"a": 1}


class Clock:
    """A fake wall clock: each reading moves time on by `step` seconds."""

    def __init__(self, step: float = 0.0):
        self.now, self.step = 0.0, step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


def test_keep_alive_bytes_do_not_stretch_the_time_limit(caplog):
    def keep_alive():
        while True:                       # a provider that only ever sends whitespace to keep the line open
            yield b" "

    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=keep_alive())))
    cfg = LLMConfig("https://openrouter.ai/api/v1", KEY, "qwen/qwen3.8-27b", timeout=120, retries=1)
    llm = LLMClient(cfg, client, sleep=lambda s: None, clock=Clock(step=50))
    with caplog.at_level(logging.INFO, logger="dscribe_ad"), pytest.raises(LLMError, match="ReadTimeout"):
        llm.chat_json("sys", "hi", None, SCHEMA)
    assert caplog.text.count("ReadTimeout") == 2 and KEY not in caplog.text        # both tries logged, no key


def test_past_deadline_fails_at_once_without_a_request():
    fake = FakeLLM([completion({"ok": True})])
    clock = Clock()
    llm = LLMClient(OR, fake.client(), sleep=lambda s: None, clock=clock)
    llm.deadline = clock.now + 3                                                  # under the 5 s minimum
    with pytest.raises(LLMError, match="time limit"):
        llm.chat_json("sys", "hi", None, SCHEMA)
    assert fake.requests == []


def test_each_answer_is_logged_without_the_key(caplog):
    reply = completion({"ok": True}, cost=0.0012)
    reply["provider"] = "SomeProvider"
    fake = FakeLLM([reply])
    with caplog.at_level(logging.INFO, logger="dscribe_ad"):
        _client(OR, fake).chat_json("sys", "hi", None, SCHEMA)
    assert "SomeProvider" in caplog.text and "$0.0012" in caplog.text and KEY not in caplog.text


def test_key_check_logs_credit_and_stops_on_a_bad_or_empty_key(caplog):
    fake = FakeLLM([])
    with caplog.at_level(logging.INFO, logger="dscribe_ad"):
        info = _client(OR, fake).check_key()
    assert info["limit_remaining"] == 29.75 and "left $29.75" in caplog.text and KEY not in caplog.text
    with pytest.raises(LLMError, match="rejected"):
        _client(OR, FakeLLM([], key=(401, {"error": {"message": "bad key"}}))).check_key()
    with pytest.raises(LLMError, match="no credit"):
        _client(OR, FakeLLM([], key=(200, {"data": {"usage": 30, "limit": 30, "limit_remaining": 0}}))).check_key()
    assert _client(VLLM, FakeLLM([])).check_key() is None                       # not OpenRouter: nothing to check


@pytest.mark.parametrize("thinking, reasoning", [("off", {"enabled": False}), ("low", {"effort": "low"}),
                                                 ("on", {"enabled": True})])
def test_thinking_setting_on_openrouter(thinking, reasoning):
    # Gemini 3.8 Flash answers HTTP 400 "Reasoning is mandatory" when thinking is off (Replicate, 2026-11-26)
    fake = FakeLLM([completion({"ok": True})])
    cfg = LLMConfig("https://openrouter.ai/api/v1", KEY, "google/gemini-3.8-flash", retries=0, thinking=thinking)
    _client(cfg, fake).chat_json("sys", "hi", None, SCHEMA)
    body = fake.requests[0]
    assert body["reasoning"] == reasoning
    assert body["max_tokens"] == (6000 if thinking == "off" else 16000)        # thinking tokens count too


def test_thinking_on_vllm_uses_the_chat_template_switch():
    fake = FakeLLM([completion({"ok": True})])
    cfg = LLMConfig("http://gpu-box:8000/v1", "", "Qwen/Qwen3.8-27B", retries=0, thinking="on")
    _client(cfg, fake).chat_json("sys", "hi", None, SCHEMA)
    assert fake.requests[0]["chat_template_kwargs"] == {"enable_thinking": True}


def test_preferred_providers_are_tried_first():
    import dataclasses

    fake = FakeLLM([completion({"ok": True})])
    _client(dataclasses.replace(OR, providers=("parasail",)), fake).chat_json("sys", "hi", None, SCHEMA, "t")
    assert fake.requests[0]["provider"] == {"data_collection": "deny", "order": ["parasail"], "allow_fallbacks": True}
    fake = FakeLLM([completion({"ok": True})])
    _client(OR, fake).chat_json("sys", "hi", None, SCHEMA, "t")
    assert fake.requests[0]["provider"] == {"data_collection": "deny", "sort": "throughput"}


def test_provider_setting_reaches_the_client():
    from dscribe_ad.config import Settings
    from dscribe_ad.service import llm_clients

    vlm, _ = llm_clients(Settings(llm_api_key="k"))
    assert vlm.cfg.providers == ("parasail",)
    vlm, _ = llm_clients(Settings(llm_api_key="k", llm_providers=""))
    assert vlm.cfg.providers == ()
