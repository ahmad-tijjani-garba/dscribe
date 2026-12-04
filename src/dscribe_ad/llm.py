"""One client for any OpenAI-compatible chat endpoint: OpenRouter (default), a vLLM server, or Ollama's /v1.

- JSON replies constrained by a JSON schema (`response_format`), images sent as data URLs.
- Thinking turned off (Qwen3.8 thinks by default): `reasoning.enabled = false` on OpenRouter,
  `chat_template_kwargs.enable_thinking = false` on vLLM/SGLang.
- OpenRouter only: `provider.data_collection = "deny"` (providers that do not store or train on the data), the
  preferred providers first (`provider.order`, falling back to any other) or else `provider.sort = "throughput"`,
  and usage accounting so each reply reports its cost.
- Thread-safe: the writer sends several calls at once.
- Retries with back-off on 408/429/5xx and network errors; a rejected key fails at once; a reply that is not valid
  JSON is asked for again once.
- A hard time limit per try (`timeout`), counted on the wall clock: bytes that only keep the connection alive do not
  extend it. An optional `deadline` for all calls together (set by the service from the video length): once it has
  passed, calls fail at once with an LLMError, so a slow provider can never keep a run going for ever.
- Every try is logged (model, seconds, provider, tokens, cost); `check_key` logs the OpenRouter key's credit.
- The API key is only ever put in the Authorization header: never logged, never in an error message.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Union

import httpx

RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
THINKING = ("off", "low", "on")
REASONING = {"off": {"enabled": False}, "low": {"effort": "low"}, "on": {"enabled": True}}    # OpenRouter's switch
_THINK = re.compile(r"<think>.*?</think>", re.S)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")

ImageInput = Union[Path, bytes, tuple]   # a path or bytes, or (label, path or bytes): the label goes right before
                                         # the image, so the model can tell which image is which
log = logging.getLogger("dscribe_ad.llm")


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
    timeout: float = 120.0     # hard limit per try, in seconds of wall-clock time
    retries: int = 3
    max_tokens: int = 6000
    temperature: float = 0.4   # see config.Settings for why these differ from the model card
    top_p: float = 0.8
    top_k: int = 20
    presence_penalty: float = 0.0
    extra: tuple = ()          # extra request-body fields as (key, value) pairs, e.g. (("reasoning_effort", "none"),)
    thinking: str = "off"      # off | low | on: some models (e.g. Gemini 3.8 Flash) refuse to run with thinking off
    providers: tuple = ()      # OpenRouter provider slugs to try first, e.g. ("parasail",); () = fastest by throughput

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
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic):
        if not cfg.api_key and cfg.is_openrouter:
            raise LLMError("no API key: set the OpenRouter key (AD_LLM_API_KEY or the openrouter_api_key input)")
        self.cfg = cfg
        self._client = client or httpx.Client(timeout=cfg.timeout)
        self._sleep = sleep
        self.clock = clock
        self.deadline: Optional[float] = None      # clock() value after which no more calls are made

    def body(self, messages: list[dict], schema: Optional[dict], name: str) -> dict:
        c = self.cfg
        thinking = c.thinking if c.thinking in THINKING else "off"
        # thinking tokens count against max_tokens, so allow more when the model may think
        max_tokens = c.max_tokens if thinking == "off" else max(c.max_tokens, 16000)
        b: dict = {"model": c.model, "messages": messages, "max_tokens": max_tokens, "temperature": c.temperature,
                   "top_p": c.top_p, "top_k": c.top_k, "presence_penalty": c.presence_penalty}
        if schema is not None:
            b["response_format"] = {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}}
        if c.is_openrouter:
            # OpenRouter's own switch for thinking; providers that ignore the JSON schema are covered by the
            # JSON check and repair round below, so we do not restrict routing to providers with every parameter
            b["reasoning"] = REASONING[thinking]
            b["provider"] = ({"data_collection": "deny", "order": list(c.providers), "allow_fallbacks": True}
                             if c.providers else {"data_collection": "deny", "sort": "throughput"})
            b["usage"] = {"include": True}
        else:
            b["chat_template_kwargs"] = {"enable_thinking": thinking != "off"}     # vLLM / SGLang
        b.update(dict(c.extra))                                         # e.g. Ollama: reasoning_effort "none"
        return b

    def _send(self, url: str, headers: dict, body: dict, limit: float) -> tuple[int, bytes]:
        """One HTTP try that gives up after `limit` seconds in total, even while bytes keep arriving."""
        t0 = self.clock()
        timeout = httpx.Timeout(limit, connect=min(limit, 20.0))
        with self._client.stream("POST", url, headers=headers, json=body, timeout=timeout) as r:
            buf = bytearray()
            for chunk in r.iter_bytes():
                buf += chunk
                if self.clock() - t0 > limit:
                    raise httpx.ReadTimeout(f"no complete answer within {limit:.0f} s")
            return r.status_code, bytes(buf)

    def _post(self, body: dict) -> dict:
        headers = {"Content-Type": "application/json", "X-Title": "dscribe-ad"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        url = self.cfg.endpoint.rstrip("/") + "/chat/completions"
        model = self.cfg.model
        last = ""
        for attempt in range(self.cfg.retries + 1):
            if attempt:
                self._sleep(min(2 ** attempt, 30))
            limit = self.cfg.timeout if self.cfg.thinking == "off" else max(self.cfg.timeout, 240.0)
            if self.deadline is not None:
                left = self.deadline - self.clock()
                if left < 5:
                    raise LLMError("time limit for the model calls reached" + (f" (last try: {last})" if last else ""))
                limit = min(limit, left)
            t0 = self.clock()
            try:
                status, raw = self._send(url, headers, body, limit)
            except (httpx.TransportError, httpx.TimeoutException) as e:
                last = f"{type(e).__name__} after {self.clock() - t0:.0f} s"
                log.warning("model %s, try %d: %s", model, attempt + 1, last)
                continue
            secs = self.clock() - t0
            if status in RETRY_STATUS:
                last = f"HTTP {status}: {_error_text(raw)}"
                log.warning("model %s, try %d: %s after %.1f s", model, attempt + 1, last, secs)
                continue
            if status in (401, 403):
                raise LLMError(f"HTTP {status}: the API key was rejected or has no credit")
            if status == 402:
                raise LLMError("HTTP 402: no credit left on the API key")
            if status >= 400:
                raise LLMError(f"HTTP {status}: {_error_text(raw)}")
            try:
                data = json.loads(raw)
            except ValueError:
                last = "the reply was not JSON"
                log.warning("model %s, try %d: %s", model, attempt + 1, last)
                continue
            if "error" in data and not data.get("choices"):
                last = f"provider error: {str(data['error'])[:200]}"
                log.warning("model %s, try %d: %s after %.1f s", model, attempt + 1, last, secs)
                continue
            u = data.get("usage") or {}
            log.info("model %s, try %d: answer in %.1f s from %s, %s tokens in, %s out, $%.4f", model, attempt + 1,
                     secs, data.get("provider") or "?", u.get("prompt_tokens", "?"), u.get("completion_tokens", "?"),
                     float(u.get("cost") or 0.0))
            return data
        raise LLMError(f"no answer from {model} after {self.cfg.retries + 1} tries ({last})")

    def check_key(self) -> Optional[dict]:
        """OpenRouter only: ask about the key before any work (GET /key). Logs credit used and left, never the key.
        A rejected or empty key raises LLMError; any other problem only logs a warning."""
        if not self.cfg.is_openrouter:
            return None
        url = self.cfg.endpoint.rstrip("/") + "/key"
        try:
            r = self._client.get(url, headers={"Authorization": f"Bearer {self.cfg.api_key}"}, timeout=20.0)
        except (httpx.TransportError, httpx.TimeoutException) as e:
            log.warning("OpenRouter key check failed: %s (going on)", type(e).__name__)
            return None
        if r.status_code in (401, 403):
            raise LLMError(f"HTTP {r.status_code}: OpenRouter rejected the API key")
        if r.status_code >= 400:
            log.warning("OpenRouter key check: HTTP %d (going on)", r.status_code)
            return None
        try:
            d = r.json().get("data") or {}
        except (ValueError, AttributeError):
            return None
        info = {k: d.get(k) for k in ("usage", "limit", "limit_remaining", "is_free_tier")}
        log.info("OpenRouter key: $%s used so far, limit %s, left %s", info["usage"],
                 "none" if info["limit"] is None else f"${info['limit']}",
                 "no limit" if info["limit_remaining"] is None else f"${info['limit_remaining']}")
        if info["limit_remaining"] is not None and float(info["limit_remaining"]) <= 0:
            raise LLMError("the OpenRouter key has no credit left (limit reached)")
        return info

    def chat_json(self, system: str, text: str, images: Optional[list[ImageInput]] = None,
                  schema: Optional[dict] = None, name: str = "reply") -> tuple[dict, Usage]:
        """Ask once (plus one repair round if the reply is not valid JSON); returns the parsed object and usage."""
        content: list[dict] = [{"type": "text", "text": text}]
        for im in images or []:
            if isinstance(im, tuple):
                label, im = im
                content.append({"type": "text", "text": label})
            content.append({"type": "image_url", "image_url": {"url": data_url(im)}})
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


def _error_text(raw: bytes) -> str:
    try:
        err = json.loads(raw).get("error", {})
        msg = err.get("message") if isinstance(err, dict) else str(err)
    except Exception:
        msg = raw.decode("utf-8", "replace")
    return (msg or "")[:300]
