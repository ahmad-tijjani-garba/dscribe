import pytest

from dscribe_ad.llm import LLMClient, LLMConfig, LLMError, parse_json_reply

from fake_llm import FakeLLM, completion

KEY = "sk-or-v1-TESTKEY-not-real"
OR = LLMConfig("https://openrouter.ai/api/v1", KEY, "qwen/qwen3.8-27b", retries=2)
VLLM = LLMConfig("http://gpu-box:8000/v1", "", "Qwen/Qwen3.8-27B", retries=2)
SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}


def _client(cfg, fake):
    return LLMClient(cfg, fake.client(), sleep=lambda s: None)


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
    assert (body["temperature"], body["top_p"], body["top_k"]) == (0.7, 0.8, 20)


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
