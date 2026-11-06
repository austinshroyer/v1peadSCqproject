"""FMP collector: estimates, earnings dates, forward calendar, profiles, market cap, prices, delistings.

Pure parsers (``parse_*``) turn documented FMP ``/stable`` payloads into rows;
``FMPCollector`` handles budgeting, persistence and resumption.

Point-in-time handling
----------------------
* ``fmp_earnings`` and ``fmp_earnings_calendar`` keep EVERY fetch as a dated
  snapshot (``snapshot_date``). A forward calendar row may be used for a
  decision only if its snapshot was taken before that decision. Vendor
  history fetched today (past announcement dates, historical consensus) is
  stored but treated as non-verifiable and only used for research features and
  cross-checks, never to schedule historical exits.
* Profile fields (sector, ETF/ADR/fund) are current-state, like SEC metadata.
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from collectors.fmp_client import FMPAccessError, FMPBudgetExceeded, FMPClient, utcnow_naive
from core.database import connect, upsert_df
from core.logging_utils import get_logger

log = get_logger(__name__)

_TIME_KEYS = ("time", "reportTime", "reportingTime", "estimatedReportTime", "timing")
_PERIOD_KEYS = ("fiscalDateEnding", "periodOfReport", "period", "fiscalPeriod", "reportPeriod")
_CONF_KEYS = ("confirmed", "isConfirmed", "confirmationStatus", "status")


def _first(d: dict, keys: tuple[str, ...]):
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return None


def _num(x) -> float:
    try:
        return float(x) if x is not None else np.nan
    except (TypeError, ValueError):
        return np.nan


def normalize_report_time(v) -> str | None:
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in ("bmo", "before market open", "pre-market", "premarket", "before"):
        return "BMO"
    if s in ("amc", "after market close", "post-market", "postmarket", "after"):
        return "AMC"
    if s in ("dmh", "during market hours", "during"):
        return "DURING"
    return s.upper()[:20] or None


# --------------------------------------------------------------------------
# Pure parsers
# --------------------------------------------------------------------------
def parse_earnings(payload: list[dict[str, Any]], snapshot: date) -> pd.DataFrame:
    """/stable/earnings?symbol=… and /stable/earnings-calendar rows → fmp_earnings rows."""
    rows = []
    for r in payload or []:
        if not r.get("symbol") or not r.get("date"):
            continue
        rows.append({
            "symbol": str(r["symbol"]).upper().replace(".", "-"),
            "date": pd.to_datetime(r["date"], errors="coerce").date(),
            "snapshot_date": snapshot,
            "eps_actual": _num(r.get("epsActual")), "eps_estimated": _num(r.get("epsEstimated")),
            "revenue_actual": _num(r.get("revenueActual")), "revenue_estimated": _num(r.get("revenueEstimated")),
            "last_updated": pd.to_datetime(r.get("lastUpdated"), errors="coerce"),
            "report_time": normalize_report_time(_first(r, _TIME_KEYS)),
            "fiscal_period": (str(_first(r, _PERIOD_KEYS)) if _first(r, _PERIOD_KEYS) is not None else None),
            "confirmed": (str(_first(r, _CONF_KEYS)) if _first(r, _CONF_KEYS) is not None else None),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["last_updated"] = pd.to_datetime(df["last_updated"]).dt.date
        df = df.dropna(subset=["date"])
    return df


def parse_profile(payload: list[dict[str, Any]]) -> dict | None:
    if not payload:
        return None
    p = payload[0]
    cik = p.get("cik")
    return {
        "symbol": str(p.get("symbol", "")).upper().replace(".", "-"),
        "cik": int(cik) if cik not in (None, "") and str(cik).strip().isdigit() else None,
        "fmp_sector": p.get("sector") or None, "fmp_industry": p.get("industry") or None,
        "fmp_is_etf": bool(p.get("isEtf")) if p.get("isEtf") is not None else None,
        "fmp_is_adr": bool(p.get("isAdr")) if p.get("isAdr") is not None else None,
        "fmp_is_fund": bool(p.get("isFund")) if p.get("isFund") is not None else None,
        "fmp_is_active": bool(p.get("isActivelyTrading")) if p.get("isActivelyTrading") is not None else None,
        "market_cap": _num(p.get("marketCap")), "price": _num(p.get("price")),
    }


def parse_market_cap(payload: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(payload or [])
    if df.empty or "marketCap" not in df:
        return pd.DataFrame(columns=["symbol", "date", "market_cap"])
    out = pd.DataFrame({"symbol": df["symbol"].astype(str).str.upper().str.replace(".", "-", regex=False),
                        "date": pd.to_datetime(df["date"], errors="coerce").dt.date,
                        "market_cap": pd.to_numeric(df["marketCap"], errors="coerce")})
    return out.dropna(subset=["date", "market_cap"])


def parse_prices(full: list[dict[str, Any]], adjusted: list[dict[str, Any]] | None, ticker: str) -> pd.DataFrame:
    """/historical-price-eod/full (split-adjusted OHLC) + /dividend-adjusted (adjClose) → daily_prices rows."""
    f = pd.DataFrame(full or [])
    if f.empty or "close" not in f:
        return pd.DataFrame()
    out = pd.DataFrame({"ticker": ticker, "date": pd.to_datetime(f["date"]).dt.date,
                        "open": pd.to_numeric(f.get("open"), errors="coerce"),
                        "high": pd.to_numeric(f.get("high"), errors="coerce"),
                        "low": pd.to_numeric(f.get("low"), errors="coerce"),
                        "close": pd.to_numeric(f["close"], errors="coerce"),
                        "volume": pd.to_numeric(f.get("volume"), errors="coerce")})
    a = pd.DataFrame(adjusted or [])
    if not a.empty and "adjClose" in a:
        a = pd.DataFrame({"date": pd.to_datetime(a["date"]).dt.date, "adj_close": pd.to_numeric(a["adjClose"], errors="coerce")})
        out = out.merge(a, on="date", how="left")
        out["source"] = "fmp"
    else:
        out["adj_close"] = np.nan
        out["source"] = "fmp_no_dividend_adj"
    out["adj_close"] = out["adj_close"].fillna(out["close"])
    return out[out["close"] > 0].sort_values("date")


def parse_splits(payload: list[dict[str, Any]], ticker: str) -> pd.DataFrame:
    rows = []
    for r in payload or []:
        num, den = _num(r.get("numerator")), _num(r.get("denominator"))
        if np.isfinite(num) and np.isfinite(den) and den > 0 and num > 0 and r.get("date"):
            rows.append({"ticker": ticker, "date": pd.to_datetime(r["date"]).date(), "action": "split",
                         "value": num / den, "source": "fmp"})
    return pd.DataFrame(rows)


def parse_delisted(payload: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(payload or [])
    if df.empty or "symbol" not in df:
        return pd.DataFrame()
    return pd.DataFrame({"symbol": df["symbol"].astype(str).str.upper(), "company_name": df.get("companyName"),
                         "exchange": df.get("exchange"),
                         "ipo_date": pd.to_datetime(df.get("ipoDate"), errors="coerce").dt.date,
                         "delisted_date": pd.to_datetime(df.get("delistedDate"), errors="coerce").dt.date})


# --------------------------------------------------------------------------
# Collector
# --------------------------------------------------------------------------
class FMPCollector:
    def __init__(self, db_path: Path, client: FMPClient) -> None:
        self.db_path = Path(db_path)
        self.client = client

    def _store(self, table: str, df: pd.DataFrame, keys: list[str]) -> int:
        if df is None or df.empty:
            return 0
        df = df.copy()
        df["fetched_at"] = utcnow_naive()
        with connect(self.db_path) as con:
            return upsert_df(con, table, df, keys)

    # ---- per-symbol --------------------------------------------------------
    def fetch_earnings(self, symbol: str) -> int:
        data = self.client.get("earnings", {"symbol": symbol, "limit": 200}, cache_key=f"earnings/{symbol}")
        return self._store("fmp_earnings", parse_earnings(data, date.today()), ["symbol", "date", "snapshot_date"])

    def fetch_profile(self, symbol: str, cik: int | None = None) -> dict | None:
        p = parse_profile(self.client.get("profile", {"symbol": symbol}, cache_key=f"profile/{symbol}"))
        if p is None:
            return None
        with connect(self.db_path) as con:
            target = cik or p["cik"]
            if target is not None:
                con.execute("""UPDATE companies SET fmp_sector = ?, fmp_industry = ?, fmp_is_etf = ?, fmp_is_adr = ?,
                               fmp_is_fund = ?, fmp_is_active = ?, fmp_fetched_at = ? WHERE cik = ?""",
                            [p["fmp_sector"], p["fmp_industry"], p["fmp_is_etf"], p["fmp_is_adr"], p["fmp_is_fund"],
                             p["fmp_is_active"], utcnow_naive(), int(target)])
        return p

    def fetch_market_cap(self, symbol: str, start: date | None = None) -> int:
        params: dict[str, Any] = {"symbol": symbol, "limit": 5000}
        if start:
            params["from"] = start.isoformat()
        df = parse_market_cap(self.client.get("historical-market-capitalization", params, cache_key=f"mcap/{symbol}"))
        return self._store("fmp_market_cap", df, ["symbol", "date"])

    def fetch_prices(self, symbol: str, start: date) -> int:
        """Alternative price source (used when price_source = 'fmp'). Two calls + splits."""
        p = {"symbol": symbol, "from": start.isoformat()}
        full = self.client.get("historical-price-eod/full", p, cache_key=f"prices/{symbol}_full")
        try:
            adj = self.client.get("historical-price-eod/dividend-adjusted", p, cache_key=f"prices/{symbol}_adj")
        except FMPBudgetExceeded:
            raise
        except FMPAccessError as e:
            log.warning("FMP dividend-adjusted prices unavailable for %s: %s", symbol, e)
            adj = None
        from collectors.price_collector import drop_incomplete_session

        df = parse_prices(full, adj, symbol)
        if df.empty:
            return 0
        df = drop_incomplete_session(df)
        with connect(self.db_path) as con:
            n = upsert_df(con, "daily_prices", df, ["ticker", "date"])
        try:
            sp = parse_splits(self.client.get("splits", {"symbol": symbol}, cache_key=f"splits/{symbol}"), symbol)
            if not sp.empty:
                with connect(self.db_path) as con:
                    upsert_df(con, "corporate_actions", sp, ["ticker", "date", "action"])
        except FMPBudgetExceeded:
            raise
        except FMPAccessError as e:
            log.warning("FMP splits unavailable for %s: %s", symbol, e)
        return n

    # ---- market-wide ---------------------------------------------------------
    def fetch_calendar(self, start: date | None = None, days: int = 90) -> int:
        """Forward earnings calendar snapshot (max 90-day window per call)."""
        start = start or date.today()
        end = start + timedelta(days=min(days, 90))
        params = {"from": start.isoformat(), "to": end.isoformat(), "includeReportTimes": "true"}
        try:
            data = self.client.get("earnings-calendar", params, cache_key=f"calendar/{date.today():%Y%m%d}")
        except FMPBudgetExceeded:
            raise
        except FMPAccessError as e:
            log.info("calendar with report times refused (%s); retrying without", e)
            params.pop("includeReportTimes")
            data = self.client.get("earnings-calendar", params, cache_key=f"calendar/{date.today():%Y%m%d}")
        df = parse_earnings(data, date.today())
        if df.empty:
            return 0
        df = df.drop(columns=["eps_actual", "revenue_actual"])
        return self._store("fmp_earnings_calendar", df, ["snapshot_date", "symbol", "date"])

    def fetch_delisted(self, max_pages: int = 20) -> int:
        frames = []
        for page in range(max_pages):
            data = self.client.get("delisted-companies", {"page": page, "limit": 100}, cache_key=f"delisted/p{page}")
            df = parse_delisted(data)
            if df.empty:
                break
            frames.append(df)
            if len(df) < 100:
                break
        return self._store("fmp_delisted", pd.concat(frames) if frames else pd.DataFrame(), ["symbol"])

    # ---- budgeted enrichment loop ------------------------------------------
    def enrich(self, companies: pd.DataFrame, refresh_days: int = 7, with_prices: bool = False,
               price_start: date | None = None, progress_cb=None) -> dict:
        """Fetch earnings + profile + market cap (+ prices) for stale companies until the budget runs out.

        companies: [cik, ticker, fmp_fetched_at]. Stale = never fetched or older than refresh_days.
        Resumable: progress is recorded per company via companies.fmp_fetched_at.
        """
        now = pd.Timestamp(utcnow_naive())
        c = companies.dropna(subset=["ticker"]).copy()
        c["fmp_fetched_at"] = pd.to_datetime(c.get("fmp_fetched_at"))
        stale = c[c["fmp_fetched_at"].isna() | (c["fmp_fetched_at"] < now - pd.Timedelta(days=refresh_days))]
        stale = stale.sort_values("fmp_fetched_at", na_position="first")
        stats = {"stale": int(len(stale)), "done": 0, "failed": 0, "budget_exhausted": False, "errors": []}
        for i, r in enumerate(stale.itertuples()):
            try:
                self.fetch_earnings(r.ticker)
                self.fetch_profile(r.ticker, int(r.cik))
                self.fetch_market_cap(r.ticker, price_start)
                if with_prices:
                    self.fetch_prices(r.ticker, price_start or date(2005, 1, 1))
                with connect(self.db_path) as con:
                    con.execute("UPDATE companies SET fmp_fetched_at = ? WHERE cik = ?", [utcnow_naive(), int(r.cik)])
                stats["done"] += 1
            except FMPBudgetExceeded:
                stats["budget_exhausted"] = True
                break
            except FMPAccessError as e:
                stats["failed"] += 1
                if len(stats["errors"]) < 5:
                    stats["errors"].append(f"{r.ticker}: {e}")
                with connect(self.db_path) as con:  # don't retry a refused symbol every run
                    con.execute("UPDATE companies SET fmp_fetched_at = ? WHERE cik = ?", [utcnow_naive(), int(r.cik)])
            if progress_cb:
                progress_cb((i + 1) / max(1, len(stale)))
        return stats
