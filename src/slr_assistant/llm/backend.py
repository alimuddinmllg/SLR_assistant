"""Local-model backends; nothing leaves the machine.

* ``OpenAICompatBackend`` talks to any OpenAI-compatible local server. Its default is Strata
  (http://127.0.0.1:8081/v1 by default, which serves one model, e.g. Qwen4-35B-A3B); llama.cpp, LM Studio and vLLM work too.
* ``OllamaBackend`` talks to Ollama (default model qwen3.5:9b).
* ``make_backend`` picks one from ``SLR_LLM_BACKEND``: ``auto`` (default: Strata when it answers, else Ollama),
  ``strata`` / ``openai`` (that server, falling back to Ollama), or ``ollama``.

Models only return JSON that matches a schema. They never fetch files, change statuses or
write exports: the application does that, after verifying every returned quote.
"""

from __future__ import annotations

import json
import os
from typing import Any, Protocol

import httpx

DEFAULT_MODEL = "qwen3.5:9b"
STRATA_URL = "http://127.0.0.1:8081/v1"  # 8081: Strata's own default 8080 is often taken (Open WebUI)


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


def setting(name: str) -> str | None:
    """An environment variable; on Windows also the user's saved value (setx), so a window or server started
    before the value was saved still finds it."""
    v = os.environ.get(name)
    if v or os.name != "nt" or os.environ.get("SLR_NO_USER_ENV"):
        return v
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            return str(winreg.QueryValueEx(k, name)[0]) or None
    except OSError:
        return None


def discover_strata_url() -> str | None:
    """The URL of a running Strata desktop server, from the ready file it writes (the app picks its own port).
    The API key is not read: set SLR_LLM_API_KEY (or STRATA_API_KEY) yourself."""
    from pathlib import Path

    for root in (Path(os.environ.get("LOCALAPPDATA") or "~").expanduser() / "Strata" / "runtime",
                 Path.home() / ".local" / "share" / "strata" / "runtime"):
        if not root.is_dir():
            continue
        for f in sorted(root.glob("*.ready.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if d.get("api_state") == "ready" and d.get("api_url"):
                return str(d["api_url"]).rstrip("/") + "/v1"
    return None


class OpenAICompatBackend:
    """OpenAI Chat Completions on a local server (Strata by default). The server's own model is used; the model
    name is sent but Strata ignores it. JSON is requested with a schema, then plain JSON mode if the server
    refuses the schema, and the application validates the result either way."""

    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None,
                 timeout: float = 900.0, client: httpx.Client | None = None, label: str = "strata",
                 max_tokens: int = 8192):
        found = None if (base_url or setting("SLR_LLM_BASE_URL") or label != "strata") else discover_strata_url()
        self.base_url = (base_url or setting("SLR_LLM_BASE_URL") or found or STRATA_URL).rstrip("/")
        if not self.base_url.startswith("http"):
            self.base_url = "http://" + self.base_url
        self.model = model or os.environ.get("SLR_STRATA_MODEL", "strata")
        self.api_key = api_key or setting("SLR_LLM_API_KEY") or setting("STRATA_API_KEY")
        self.client = client or httpx.Client(timeout=timeout)
        self.max_tokens = max_tokens
        self.num_ctx = 0  # the server's context is set when it starts (strata launch --context 64k)
        self.think = os.environ.get("SLR_LLM_THINK", "0").lower() in ("1", "true", "yes")
        self.label = label
        self.problem = "is not running"
        self._schema_ok = True  # becomes False if the server rejects json_schema
        self._kwargs_ok = True  # becomes False if the server rejects chat_template_kwargs
        self.name = f"{label}:{self.model}"
        self.host = self.base_url

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def available(self) -> bool:
        try:
            r = self.client.get(f"{self.base_url}/models", headers=self._headers(), timeout=3)
        except httpx.HTTPError:
            return False
        if r.status_code in (401, 403):
            self.problem = "is running but needs its API key: set SLR_LLM_API_KEY"
            return False
        if r.status_code != 200:
            return False
        try:  # a real OpenAI-compatible server answers with a JSON model list (not, say, a web UI's HTML page)
            data = r.json().get("data")
        except (ValueError, AttributeError):
            return False
        if not isinstance(data, list):
            return False
        ids = [m.get("id") for m in data if isinstance(m, dict) and m.get("id")]
        if ids and self.model == "strata":
            self.name = f"{self.label}:{ids[0]}"
        return True

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> Any:
        sys_json = system + "\nAnswer with one JSON object that matches this JSON schema:\n" + json.dumps(schema)
        for attempt in range(4):
            body: dict[str, Any] = {"model": self.model, "temperature": 0, "max_tokens": self.max_tokens,
                                    "messages": [{"role": "system", "content": sys_json if not self._schema_ok else system},
                                                 {"role": "user", "content": user}]}
            body["response_format"] = ({"type": "json_schema", "json_schema": {"name": "result", "schema": schema}}
                                       if self._schema_ok else {"type": "json_object"})
            if self._kwargs_ok and not self.think:  # Qwen-family templates: answer without a thinking block
                body["chat_template_kwargs"] = {"enable_thinking": False}
                if self.label == "strata":  # Strata's own switch: no thinking budget, so the tokens go to the answer
                    body["reasoning_budget_tokens"] = 0
            r = self.client.post(f"{self.base_url}/chat/completions", json=body, headers=self._headers())
            if r.status_code == 400 and self._kwargs_ok and "chat_template_kwargs" in body and \
                    any(w in r.text.lower() for w in ("chat_template", "reasoning_budget", "unknown", "unexpected")):
                self._kwargs_ok = False
                continue
            if r.status_code in (400, 422, 502) and self._schema_ok and attempt < 3:
                # schema refused, or output failed the server's own validation: retry in plain JSON mode
                self._schema_ok = False
                continue
            if r.status_code in (401, 403):
                raise RuntimeError(f"{self.label} at {self.base_url} needs an API key: set SLR_LLM_API_KEY")
            r.raise_for_status()
            msg = r.json()["choices"][0]["message"]
            return json.loads(_strip_fences(msg.get("content") or ""))
        raise RuntimeError(f"{self.label} at {self.base_url} did not return JSON")


# ------------------------------------------------------------------------------ starting Strata like Ollama

_launch: dict[str, Any] = {"proc": None, "at": 0.0, "log": None}


def strata_cmd() -> Any:
    """The newest strata.cmd of the desktop install (or the Linux 'strata' on PATH), or None."""
    import shutil
    from pathlib import Path

    root = Path(os.environ.get("LOCALAPPDATA") or "~").expanduser() / "Strata" / "components" / "control"
    found = []
    for d in root.glob("*/bin/strata.cmd") if root.is_dir() else []:
        try:
            found.append((tuple(int(x) for x in d.parent.parent.name.split(".")), d))
        except ValueError:
            continue
    if found:
        return max(found)[1]
    w = shutil.which("strata")
    return Path(w) if w else None


def can_start_strata() -> bool:
    return (str(setting("SLR_STRATA_AUTOSTART") or "1").lower() not in ("0", "false", "no")
            and bool(setting("SLR_LLM_API_KEY")) and strata_cmd() is not None)


def start_strata(base_url: str, log: Any = None) -> bool:
    """Start Strata in the background with the saved key, on the port of ``base_url``. Returns at once; the model
    takes a few minutes to load. Settings: SLR_STRATA_MODEL_PACK (default Compact), SLR_STRATA_CONTEXT (64k)."""
    import subprocess
    import tempfile
    import time
    from pathlib import Path
    from urllib.parse import urlparse

    proc = _launch["proc"]
    if proc is not None and (proc.poll() is None or proc.returncode == 0) and time.time() - _launch["at"] < 1800:
        return True  # already launched by this program
    cmd = strata_cmd()
    key = setting("SLR_LLM_API_KEY")
    if cmd is None or not key:
        return False
    port = str(urlparse(base_url).port or 8081)
    args = [str(cmd), "launch", "--model", setting("SLR_STRATA_MODEL_PACK") or "Compact", "--port", port,
            "--api-key-env", "SLR_LLM_API_KEY", "--context", setting("SLR_STRATA_CONTEXT") or "64k", "--no-tui",
            "--yes"]
    logf = Path(tempfile.gettempdir()) / "slr_strata_launch.log"
    flags = 0
    if os.name == "nt":  # its own process group, no window: it keeps serving after this program exits
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
    with open(logf, "ab") as out:
        _launch["proc"] = subprocess.Popen(args, env={**os.environ, "SLR_LLM_API_KEY": key}, stdout=out,
                                           stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=flags)
    _launch.update(at=time.time(), log=str(logf))
    if log:
        log(f"note: starting Strata ({args[4]}) on port {port}; loading takes a few minutes (log: {logf})")
    return True


def strata_starting() -> bool:
    import time

    proc = _launch["proc"]
    return proc is not None and (proc.poll() is None or proc.returncode == 0) and time.time() - _launch["at"] < 1800


def _launch_error() -> str | None:
    from pathlib import Path

    proc = _launch["proc"]
    if proc is None or proc.poll() in (None, 0):
        return None
    try:
        tail = Path(_launch["log"]).read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:]
    except OSError:
        tail = []
    return "Strata could not start" + (f": {tail[0][:200]}" if tail else "")


def make_backend(model: str | None = None, provider: str | None = None, log: Any = None,
                 wait: float = 900) -> OllamaBackend | OpenAICompatBackend | None:
    """The local model to use, or None when none answers. See the module docstring for SLR_LLM_BACKEND.

    When Strata is chosen (or auto) but not running, and its key is saved, it is started like Ollama is, and this
    waits up to ``wait`` seconds for the model to load (0: start it and use Ollama meanwhile)."""
    import time

    choice = (provider or setting("SLR_LLM_BACKEND") or "auto").lower()
    tried = []
    if choice in ("auto", "strata", "openai"):
        oa = OpenAICompatBackend(model=model if choice != "auto" else None,
                                 label="strata" if choice != "openai" else "openai")
        if oa.available():
            return oa
        if oa.label == "strata" and oa.problem == "is not running" and can_start_strata() and \
                start_strata(oa.base_url, log):
            end, said = time.time() + wait, time.time()
            while time.time() < end and _launch_error() is None:
                time.sleep(5)
                if oa.available():
                    if log:
                        log(f"note: Strata is ready ({oa.name})")
                    return oa
                if log and time.time() - said > 60:
                    log("note: still waiting for Strata to load the model")
                    said = time.time()
            oa.problem = _launch_error() or ("is starting (the model is still loading)" if strata_starting()
                                              else "is not running")
        tried.append(f"{oa.label} at {oa.base_url} {oa.problem}")
    if choice in ("auto", "strata", "openai", "ollama"):
        ol = OllamaBackend(model if choice == "ollama" or (model and ":" in model) else None)
        if ol.available():
            if tried and log:
                log(f"note: {tried[0]}; using Ollama ({ol.model}) instead")
            return ol
        tried.append(f"Ollama at {ol.host}")
    else:
        raise ValueError(f"SLR_LLM_BACKEND must be auto, strata, openai or ollama, not {choice!r}")
    if log:
        log("note: no local model answered (" + "; ".join(tried) + "); continuing without it")
    return None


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
