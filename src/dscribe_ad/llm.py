"""One client for any OpenAI-compatible chat endpoint: OpenRouter (default), a vLLM server, or Ollama's /v1.

- JSON replies constrained by a JSON schema (`response_format`), images sent as data URLs.
- Thinking turned off (Qwen3.8 thinks by default): `reasoning.enabled = false` on OpenRouter,
  `chat_template_kwargs.enable_thinking = false` on vLLM/SGLang.
- OpenRouter only: `provider.data_collection = "deny"` (providers that do not store or train on the data),
  `provider.sort = "throughput"`, and usage accounting so each reply reports its cost.
- Retries with back-off on 408/429/5xx and network errors; a rejected key fails at once; a reply that is not valid
  JSON is asked for again once.
- The API key is only ever put in the Authorization header: never logged, never in an error message.
"""

from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Union

import httpx

RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
_THINK = re.compile(r"<think>.*?</think>", re.S)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")

ImageInput = Union[Path, bytes]


class LLMError(RuntimeError):
    """The model could not give a usable answer. `truncated` is set when the reply hit max_tokens."""

    def __init__(self, msg: str, truncated: bool = False):
        super().__init__(msg)
        self.truncated = truncated


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0

    def add(self, other: "Usage") -> "Usage":
        self.calls += other.calls
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cost_usd += other.cost_usd
        self.seconds += other.seconds
        return self


@dataclass(frozen=True)
class LLMConfig:
    endpoint: str
    api_key: str
    model: str
    timeout: float = 180.0
    retries: int = 3
    max_tokens: int = 6000
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    presence_penalty: float = 1.0
    extra: tuple = ()          # extra request-body fields as (key, value) pairs, e.g. (("reasoning_effort", "none"),)

    def __repr__(self) -> str:  # never show the key
        return f"LLMConfig(endpoint={self.endpoint!r}, model={self.model!r})"

    @property
    def is_openrouter(self) -> bool:
        return "openrouter.ai" in self.endpoint


def data_url(img: ImageInput) -> str:
    raw = img if isinstance(img, bytes) else Path(img).read_bytes()
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")


def parse_json_reply(text: str) -> dict:
    """The JSON object in a reply, after removing thinking blocks and code fences."""
    text = _FENCE.sub("", _THINK.sub("", text or "").strip()).strip()
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError("reply is JSON but not an object")
    return obj


class LLMClient:
    def __init__(self, cfg: LLMConfig, client: Optional[httpx.Client] = None,
                 sleep: Callable[[float], None] = time.sleep):
        if not cfg.api_key and cfg.is_openrouter:
            raise LLMError("no API key: set the OpenRouter key (AD_LLM_API_KEY or the openrouter_api_key input)")
        self.cfg = cfg
        self._client = client or httpx.Client(timeout=cfg.timeout)
        self._sleep = sleep

    def body(self, messages: list[dict], schema: Optional[dict], name: str) -> dict:
        c = self.cfg
        b: dict = {"model": c.model, "messages": messages, "max_tokens": c.max_tokens, "temperature": c.temperature,
                   "top_p": c.top_p, "top_k": c.top_k, "presence_penalty": c.presence_penalty}
        if schema is not None:
            b["response_format"] = {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}}
        if c.is_openrouter:
            # OpenRouter's own switch for thinking; providers that ignore the JSON schema are covered by the
            # JSON check and repair round below, so we do not restrict routing to providers with every parameter
            b["reasoning"] = {"enabled": False}
            b["provider"] = {"data_collection": "deny", "sort": "throughput"}
            b["usage"] = {"include": True}
        else:
            b["chat_template_kwargs"] = {"enable_thinking": False}     # vLLM / SGLang
        b.update(dict(c.extra))                                         # e.g. Ollama: reasoning_effort "none"
        return b

    def _post(self, body: dict) -> dict:
        headers = {"Content-Type": "application/json", "X-Title": "dscribe-ad"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        url = self.cfg.endpoint.rstrip("/") + "/chat/completions"
        last = ""
        for attempt in range(self.cfg.retries + 1):
            if attempt:
                self._sleep(min(2 ** attempt, 30))
            try:
                r = self._client.post(url, headers=headers, json=body)
            except (httpx.TransportError, httpx.TimeoutException) as e:
                last = type(e).__name__
                continue
            if r.status_code in RETRY_STATUS:
                last = f"HTTP {r.status_code}"
                continue
            if r.status_code in (401, 403):
                raise LLMError(f"HTTP {r.status_code}: the API key was rejected or has no credit")
            if r.status_code == 402:
                raise LLMError("HTTP 402: no credit left on the API key")
            if r.status_code >= 400:
                raise LLMError(f"HTTP {r.status_code}: {_error_text(r)}")
            data = r.json()
            if "error" in data and not data.get("choices"):
                last = f"provider error: {str(data['error'])[:200]}"
                continue
            return data
        raise LLMError(f"no answer from {self.cfg.model} after {self.cfg.retries + 1} tries ({last})")

    def chat_json(self, system: str, text: str, images: Optional[list[ImageInput]] = None,
                  schema: Optional[dict] = None, name: str = "reply") -> tuple[dict, Usage]:
        """Ask once (plus one repair round if the reply is not valid JSON); returns the parsed object and usage."""
        content: list[dict] = [{"type": "text", "text": text}]
        content += [{"type": "image_url", "image_url": {"url": data_url(im)}} for im in images or []]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        usage = Usage()
        for repair in (False, True):
            t0 = time.perf_counter()
            data = self._post(self.body(messages, schema, name))
            usage.add(_usage(data, time.perf_counter() - t0))
            choice = (data.get("choices") or [{}])[0]
            reply = (choice.get("message") or {}).get("content") or ""
            if choice.get("finish_reason") == "length":
                raise LLMError(f"reply cut off at max_tokens ({self.cfg.max_tokens})", truncated=True)
            try:
                return parse_json_reply(reply), usage
            except (ValueError, json.JSONDecodeError):
                if repair:
                    raise LLMError("the model's reply was not valid JSON, twice") from None
                messages = messages + [
                    {"role": "assistant", "content": reply},
                    {"role": "user", "content": "That was not a valid JSON object for the schema. "
                                                "Reply with the JSON object only, nothing else."}]
        raise AssertionError("unreachable")


def _usage(data: dict, seconds: float) -> Usage:
    u = data.get("usage") or {}
    return Usage(1, int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0),
                 float(u.get("cost") or 0.0), seconds)


def _error_text(r: httpx.Response) -> str:
    try:
        err = r.json().get("error", {})
        msg = err.get("message") if isinstance(err, dict) else str(err)
    except Exception:
        msg = r.text
    return (msg or "")[:300]
