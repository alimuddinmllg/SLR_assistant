"""Polite HTTP client: per-host rate limiting, retry with backoff on 429/5xx, timeouts."""

from __future__ import annotations

import os
import re
import time
from typing import Any
from urllib.parse import urlparse

import httpx

USER_AGENT = "slr-assistant/1.0 (systematic review tool)"


def ssl_verify() -> Any:
    """TLS trust from the operating system's certificate store when `truststore` is installed.

    Antivirus suites and company proxies that inspect HTTPS (AVG, Avast, Zscaler, ...) install their
    own root in the OS store; Python's bundled certifi list does not know it, so every request
    would fail with CERTIFICATE_VERIFY_FAILED. Set SLR_TLS=certifi to force the bundled list.
    """
    if os.environ.get("SLR_TLS", "").lower() == "certifi":
        return True
    try:
        import ssl

        import truststore
    except ImportError:
        return True
    return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


class HttpError(RuntimeError):
    pass


class PoliteClient:
    def __init__(self, min_interval: dict[str, float] | None = None, max_retries: int = 4,
                 timeout: float = 30.0, client: httpx.Client | None = None, sleep=time.sleep):
        self.min_interval = {"export.arxiv.org": 3.0, "api.semanticscholar.org": 1.1, "api.openalex.org": 0.12,
                             "api.crossref.org": 0.1}  # OpenAlex: 10 req/s without key
        if min_interval:
            self.min_interval.update(min_interval)
        self.max_retries = max_retries
        self._last: dict[str, float] = {}
        self._sleep = sleep
        headers = {"User-Agent": USER_AGENT}
        if key := os.environ.get("S2_API_KEY"):
            headers["x-api-key"] = key
        self.client = client or httpx.Client(timeout=timeout, headers=headers, follow_redirects=True,
                                             verify=ssl_verify())

    def _throttle(self, host: str) -> None:
        gap = self.min_interval.get(host, 0.0)
        last = self._last.get(host)
        if last is not None and gap:
            wait = gap - (time.monotonic() - last)
            if wait > 0:
                self._sleep(wait)
        self._last[host] = time.monotonic()

    def get(self, url: str, params: dict[str, Any] | None = None) -> httpx.Response:
        return self._request("GET", url, params, None)

    def post_json(self, url: str, params: dict[str, Any] | None, body: Any) -> Any:
        return self._request("POST", url, params, body).json()

    def _request(self, method: str, url: str, params: dict[str, Any] | None, body: Any) -> httpx.Response:
        host = urlparse(url).netloc
        err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._throttle(host)
            try:
                r = (self.client.get(url, params=params) if method == "GET"
                     else self.client.post(url, params=params, json=body))
            except httpx.TransportError as e:  # network hiccup
                if "CERTIFICATE_VERIFY_FAILED" in str(e):  # retrying cannot fix a trust problem
                    raise HttpError(f"TLS certificate for {host} not trusted ({e}). If an antivirus or proxy "
                                    "inspects HTTPS, `pip install truststore` lets Python use the Windows "
                                    "certificate store.") from e
                err = e
            else:
                if r.status_code == 200:
                    return r
                if r.status_code == 429 and re.search(r"insufficient budget|daily (budget|limit)", r.text[:500], re.I):
                    # a spent daily budget does not come back by waiting a few seconds
                    raise HttpError(f"429 from {host}: daily request budget used up (resets at midnight UTC). "
                                    "Set OPENALEX_API_KEY (free at openalex.org) for a larger budget.")
                if r.status_code in (429, 500, 502, 503, 504):
                    retry_after = r.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else 2 ** attempt
                    err = HttpError(f"{r.status_code} from {host}")
                    if attempt < self.max_retries:
                        self._sleep(min(delay, 60))
                    continue
                raise HttpError(f"{r.status_code} from {host}: {r.text[:300]}")
            if attempt < self.max_retries:
                self._sleep(min(2 ** attempt, 60))
        raise HttpError(f"giving up on {url} after {self.max_retries + 1} attempts: {err}")

    def get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        return self.get(url, params).json()
