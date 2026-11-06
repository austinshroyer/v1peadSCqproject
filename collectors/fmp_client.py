"""Financial Modeling Prep (FMP) HTTP client – the vendor behind CapEdge's market data.

CapEdge (capedge.com) itself has no public API: it is a free web front-end over
SEC EDGAR filings plus FMP market data. This system already reads EDGAR
directly, so "CapEdge support" is implemented by talking to FMP's documented
``/stable`` REST API with the user's own key.

* API key from ``FMP_API_KEY`` (never hard-coded, never logged).
* Daily call budget (free plan: 250 calls/day) tracked in the ``api_usage``
  table so a capped run stops cleanly and resumes the next day.
* Rate limiting for paid plans (calls/minute).
* FMP reports errors as HTTP 200 with ``{"Error Message": ...}`` – these are
  raised as ``FMPAccessError`` (plan restrictions, invalid key, limits).
* Every payload is stored gzip-compressed under ``data/raw/fmp/`` (raw layer).
"""
from __future__ import annotations

import gzip
import json
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import requests

from collectors.http import RateLimiter
from core.database import connect
from core.logging_utils import get_logger

log = get_logger(__name__)
FMP_BASE = "https://financialmodelingprep.com/stable"


class FMPAccessError(RuntimeError):
    """Invalid key, plan restriction, or vendor-side error."""


class FMPBudgetExceeded(FMPAccessError):
    """Daily call budget reached – resume on the next run."""


class FMPClient:
    def __init__(self, api_key: str, raw_dir: Path, db_path: Path | None = None, daily_budget: int = 240,
                 per_minute: int = 250, timeout: float = 30.0, session: requests.Session | None = None) -> None:
        if not api_key:
            raise FMPAccessError("FMP_API_KEY is not configured (Settings & Data → Credentials).")
        self._key = api_key
        self.raw_dir = Path(raw_dir) / "fmp"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = Path(db_path) if db_path else None
        self.daily_budget = int(daily_budget)
        self.limiter = RateLimiter(max(per_minute, 1) / 60.0)
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": "PEAD-Research-Terminal/1.0"})
        self.n_requests = 0

    # ---- budget -----------------------------------------------------------
    def calls_today(self) -> int:
        if self.db_path is None:
            return self.n_requests
        with connect(self.db_path, read_only=True) as con:
            r = con.execute("SELECT calls FROM api_usage WHERE source = 'fmp' AND day = ?", [date.today()]).fetchone()
        return int(r[0]) if r else 0

    def remaining_budget(self) -> int:
        return max(0, self.daily_budget - self.calls_today())

    def _count_call(self) -> None:
        self.n_requests += 1
        if self.db_path is None:
            return
        with connect(self.db_path) as con:
            con.execute("""INSERT INTO api_usage (source, day, calls) VALUES ('fmp', ?, 1)
                           ON CONFLICT (source, day) DO UPDATE SET calls = api_usage.calls + 1""", [date.today()])

    # ---- requests --------------------------------------------------------
    def get(self, path: str, params: dict[str, Any] | None = None, cache_key: str | None = None,
            max_retries: int = 4) -> Any:
        if self.remaining_budget() <= 0:
            raise FMPBudgetExceeded(f"FMP daily call budget ({self.daily_budget}) reached; will resume next run.")
        q = dict(params or {})
        q["apikey"] = self._key
        url = f"{FMP_BASE}/{path.lstrip('/')}"
        delay = 1.0
        last: Exception | None = None
        for _ in range(max_retries):
            self.limiter.wait()
            try:
                r = self.session.get(url, params=q, timeout=self.timeout)
            except requests.RequestException as e:
                last = e
                time.sleep(delay)
                delay = min(delay * 2, 20)
                continue
            self._count_call()
            if r.status_code == 429 or r.status_code >= 500:
                last = FMPAccessError(f"HTTP {r.status_code} for {path}")
                time.sleep(delay)
                delay = min(delay * 2, 20)
                continue
            if r.status_code in (401, 402, 403):
                raise FMPAccessError(f"FMP refused {path} (HTTP {r.status_code}): {self._error_text(r)}")
            try:
                data = r.json()
            except ValueError as e:
                raise FMPAccessError(f"Non-JSON response from FMP for {path}") from e
            if isinstance(data, dict) and ("Error Message" in data or "error" in data):
                raise FMPAccessError(f"FMP error for {path}: {data.get('Error Message') or data.get('error')}")
            if cache_key:
                self.save_raw(cache_key, r.content)
            return data
        raise FMPAccessError(f"FMP request failed after retries: {path}: {last}")

    @staticmethod
    def _error_text(r: requests.Response) -> str:
        try:
            d = r.json()
            return str(d.get("Error Message") or d)[:300] if isinstance(d, dict) else str(d)[:300]
        except ValueError:
            return r.text[:300]

    def save_raw(self, cache_key: str, content: bytes) -> Path:
        p = self.raw_dir / f"{cache_key}.json.gz"
        p.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(p, "wb") as f:
            f.write(content)
        return p

    def load_raw(self, cache_key: str) -> Any | None:
        p = self.raw_dir / f"{cache_key}.json.gz"
        if not p.exists():
            return None
        with gzip.open(p, "rb") as f:
            return json.loads(f.read())


def utcnow_naive() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)
