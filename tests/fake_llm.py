"""A fake OpenAI-compatible server for tests: records each request body and answers from a script."""

from __future__ import annotations

import json
from typing import Callable, Union

import httpx

Reply = Union[dict, tuple[int, dict], Callable[[dict], Union[dict, tuple[int, dict]]]]


def completion(content: Union[str, dict], finish: str = "stop", prompt_tokens: int = 100, completion_tokens: int = 20,
               cost: float = 0.0001) -> dict:
    text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "cost": cost}}


class FakeLLM:
    def __init__(self, replies: list[Reply], key: tuple[int, dict] | None = None):
        self.replies = list(replies)
        self.requests: list[dict] = []
        self.headers: list[dict] = []
        self.key_checks = 0
        # answer to OpenRouter's key check (GET /key); not counted in requests
        self.key = key or (200, {"data": {"usage": 0.25, "limit": 30, "limit_remaining": 29.75, "is_free_tier": False}})

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/key"):
            self.key_checks += 1
            return httpx.Response(self.key[0], json=self.key[1])
        body = json.loads(request.content)
        self.requests.append(body)
        self.headers.append(dict(request.headers))
        r = self.replies[min(len(self.requests), len(self.replies)) - 1]
        if callable(r):
            r = r(body)
        status, payload = r if isinstance(r, tuple) else (200, r)
        return httpx.Response(status, json=payload)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))

    @staticmethod
    def user_text(body: dict) -> str:
        content = body["messages"][1]["content"]
        return content if isinstance(content, str) else content[0]["text"]

    @staticmethod
    def images(body: dict) -> int:
        content = body["messages"][1]["content"]
        return 0 if isinstance(content, str) else sum(1 for c in content if c.get("type") == "image_url")
