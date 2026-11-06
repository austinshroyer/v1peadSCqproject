"""Polite, rate-limited HTTP client for SEC EDGAR with raw-payload caching."""
from __future__ import annotations

import gzip
import hashlib
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from core.logging_utils import get_logger

log = get_logger(__name__)


class SECAccessError(RuntimeError):
    pass


class RateLimiter:
    def __init__(self, per_second: float) -> None:
        self.min_interval = 1.0 / max(per_second, 0.1)
        self._last = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delta = now - self._last
            if delta < self.min_interval:
                time.sleep(self.min_interval - delta)
            self._last = time.monotonic()


class SECClient:
    """Thin wrapper around requests with SEC fair-access compliance.

    * Requires a descriptive User-Agent with a contact email (SEC policy).
    * Default 8 requests/second (SEC limit is 10).
    * Retries 429/5xx with exponential back-off.
    * Optionally persists each raw payload (gzip) under data/raw/sec/.
    """

    def __init__(self, user_agent: str, raw_dir: Path, per_second: float = 8.0, timeout: float = 30.0) -> None:
        if not user_agent or "@" not in user_agent:
            raise SECAccessError(
                "SEC_USER_AGENT is not configured. Set it in .env or the Settings page, "
                "e.g. 'Your Name your.email@domain.com' (SEC fair-access policy)."
            )
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self.limiter = RateLimiter(per_second)
        self.timeout = timeout
        self.raw_dir = Path(raw_dir) / "sec"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.n_requests = 0

    def get(self, url: str, max_retries: int = 5) -> requests.Response:
        delay = 1.0
        last: Exception | None = None
        for attempt in range(max_retries):
            self.limiter.wait()
            try:
                r = self.session.get(url, timeout=self.timeout)
                self.n_requests += 1
                if r.status_code == 200:
                    return r
                if r.status_code == 404:
                    r.raise_for_status()
                if r.status_code in (403,) and attempt == 0:
                    log.warning("SEC returned 403 for %s – check SEC_USER_AGENT", url)
                if r.status_code in (403, 429, 500, 502, 503, 504):
                    last = requests.HTTPError(f"{r.status_code} for {url}")
                    time.sleep(delay)
                    delay = min(delay * 2, 30)
                    continue
                r.raise_for_status()
            except requests.HTTPError as e:
                if getattr(e.response, "status_code", None) == 404:
                    raise
                last = e
                time.sleep(delay)
                delay = min(delay * 2, 30)
            except requests.RequestException as e:
                last = e
                time.sleep(delay)
                delay = min(delay * 2, 30)
        raise SECAccessError(f"GET failed after {max_retries} attempts: {url}: {last}")

    def get_json(self, url: str, cache_key: str | None = None) -> dict[str, Any]:
        r = self.get(url)
        data = r.json()
        if cache_key:
            self.save_raw(cache_key, r.content)
        return data

    def get_text(self, url: str, cache_key: str | None = None) -> str:
        r = self.get(url)
        if cache_key:
            self.save_raw(cache_key, r.content)
        return r.text

    def raw_path(self, cache_key: str) -> Path:
        return self.raw_dir / f"{cache_key}.gz"

    def save_raw(self, cache_key: str, content: bytes) -> Path:
        p = self.raw_path(cache_key)
        p.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(p, "wb") as f:
            f.write(content)
        return p

    def load_raw_json(self, cache_key: str) -> dict[str, Any] | None:
        p = self.raw_path(cache_key)
        if not p.exists():
            return None
        try:
            with gzip.open(p, "rb") as f:
                return json.loads(f.read())
        except Exception:
            return None


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def utcnow_naive() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)
