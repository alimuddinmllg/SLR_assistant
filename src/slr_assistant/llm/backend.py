"""Local-model backends. Default is Ollama (fits the 16 GB GPU plan); nothing leaves the machine.

Models only return JSON that matches a schema. They never fetch files, change statuses or
write exports: the application does that, after verifying every returned quote.
"""

from __future__ import annotations

import json
import os
from typing import Any, Protocol

import httpx

DEFAULT_MODEL = "qwen3.5:9b"


class LLMBackend(Protocol):
    name: str

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> Any: ...


class OllamaBackend:
    def __init__(self, model: str | None = None, host: str | None = None, timeout: float = 600.0,
                 num_ctx: int = 16384, client: httpx.Client | None = None):
        self.model = model or os.environ.get("SLR_LLM_MODEL", DEFAULT_MODEL)
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.num_ctx = num_ctx
        # Reasoning models (qwen3.x, deepseek-r1) answer far faster with thinking off, and the JSON schema
        # already constrains the output. SLR_LLM_THINK=1 turns it back on.
        self.think: bool | None = os.environ.get("SLR_LLM_THINK", "0").lower() in ("1", "true", "yes")
        self.client = client or httpx.Client(timeout=timeout)
        self.name = f"ollama:{self.model}"

    def available(self) -> bool:
        try:
            r = self.client.get(f"{self.host}/api/tags", timeout=3)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> Any:
        body: dict[str, Any] = {
            "model": self.model, "stream": False, "format": schema,
            "options": {"temperature": 0, "num_ctx": self.num_ctx},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if self.think is not None:
            body["think"] = self.think
        r = self.client.post(f"{self.host}/api/chat", json=body)
        if r.status_code == 400 and "think" in r.text.lower() and "think" in body:
            self.think = None  # model or server without a thinking switch
            body.pop("think")
            r = self.client.post(f"{self.host}/api/chat", json=body)
        if r.status_code == 404 and "not found" in r.text.lower():
            raise RuntimeError(f"Ollama has no model {self.model!r}: run `ollama pull {self.model}` "
                               "or set SLR_LLM_MODEL to one listed by `ollama list`")
        r.raise_for_status()
        content = r.json()["message"]["content"]
        return json.loads(_strip_fences(content))


class StaticBackend:
    """Deterministic backend for tests and dry runs: returns a fixed payload (or a callable's result)."""

    def __init__(self, payload: Any, name: str = "static"):
        self.payload = payload
        self.name = name
        self.calls: list[tuple[str, str]] = []

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> Any:
        self.calls.append((system, user))
        return self.payload(system, user) if callable(self.payload) else self.payload


def _strip_fences(text: str) -> str:
    """Some models wrap JSON in ```json fences or prepend a <think> block even with a schema."""
    t = text.strip()
    if "</think>" in t:
        t = t.split("</think>", 1)[1].strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t[3:]
        t = t.rsplit("```", 1)[0]
    return t.strip()
