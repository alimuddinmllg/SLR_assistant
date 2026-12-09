"""Local-model backends. Default is Ollama (fits the 16 GB GPU plan); nothing leaves the machine.

Models only return JSON that matches a schema. They never fetch files, change statuses or
write exports: the application does that, after verifying every returned quote.
"""

from __future__ import annotations

import json
import os
from typing import Any, Protocol

import httpx


class LLMBackend(Protocol):
    name: str

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> Any: ...


class OllamaBackend:
    def __init__(self, model: str | None = None, host: str | None = None, timeout: float = 600.0,
                 num_ctx: int = 16384, client: httpx.Client | None = None):
        self.model = model or os.environ.get("SLR_LLM_MODEL", "qwen3:8b")
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.num_ctx = num_ctx
        self.client = client or httpx.Client(timeout=timeout)
        self.name = f"ollama:{self.model}"

    def available(self) -> bool:
        try:
            r = self.client.get(f"{self.host}/api/tags", timeout=3)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> Any:
        body = {
            "model": self.model, "stream": False, "format": schema,
            "options": {"temperature": 0, "num_ctx": self.num_ctx},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        r = self.client.post(f"{self.host}/api/chat", json=body)
        r.raise_for_status()
        content = r.json()["message"]["content"]
        return json.loads(content)


class StaticBackend:
    """Deterministic backend for tests and dry runs: returns a fixed payload (or a callable's result)."""

    def __init__(self, payload: Any, name: str = "static"):
        self.payload = payload
        self.name = name
        self.calls: list[tuple[str, str]] = []

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> Any:
        self.calls.append((system, user))
        return self.payload(system, user) if callable(self.payload) else self.payload
