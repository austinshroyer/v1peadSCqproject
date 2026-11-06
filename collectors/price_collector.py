"""Daily price collector (yfinance, free).

* Downloads split-adjusted OHLC, dividend+split adjusted close, volume and
  split events (``actions=True``) in batches.
* Incremental: for each ticker only fetches from (last stored date − 5 days)
  so late corrections are picked up; duplicates are impossible because rows
  are upserted on (ticker, date).
* Raw batches are written as parquet under data/raw/prices/ before parsing.

Limitations (surfaced in the UI):
* Yahoo only serves *currently listed* tickers → delisted companies are
  missing (survivorship bias in historical backtests).
* Yahoo has no historical market cap; we compute it point-in-time from SEC
  share counts (see core.universe).
* Prices are vendor data and occasionally contain errors; core.data_validation
  flags outliers.
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from collectors.http import utcnow_naive
from core.database import connect, upsert_df
from core.logging_utils import get_logger

log = get_logger(__name__)


def _yf():
    import logging

    import yfinance as yf  # imported lazily so tests don't need network libs configured

    logging.getLogger("yfinance").setLevel(logging.CRITICAL)  # failures are counted and logged by us
    return yf


def drop_incomplete_session(df: pd.DataFrame, now_utc: pd.Timestamp | None = None) -> pd.DataFrame:
    """Remove today's bar until the session is final (16:30 New York time).

    Yahoo serves a live, partial bar during market hours; storing it as a
    'close' would leak intraday noise into features and paper fills.
    """
    now = (now_utc or pd.Timestamp.now(tz="UTC")).tz_convert("America/New_York")
    if now.time() < pd.Timestamp("16:30").time():
        return df[pd.to_datetime(df["date"]) < pd.Timestamp(now.date())]
    return df[pd.to_datetime(df["date"]) <= pd.Timestamp(now.date())]


def normalize_yf_frame(raw: pd.DataFrame, tickers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Turn a yfinance multi-ticker download into long price + split frames."""
    prices, splits = [], []
    if raw is None or raw.empty:
        return pd.DataFrame(), pd.DataFrame()
    multi = isinstance(raw.columns, pd.MultiIndex)
    for t in tickers:
        try:
            sub = raw[t] if multi else raw
        except KeyError:
            continue
        if sub is None or sub.empty:
            continue
        sub = sub.copy()
        sub.columns = [str(c).lower().replace(" ", "_") for c in sub.columns]
        if "close" not in sub:
            continue
        sub = sub.dropna(subset=["close"])
        if sub.empty:
            continue
        idx = pd.to_datetime(sub.index)
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_localize(None)
        df = pd.DataFrame({
            "ticker": t, "date": idx.date,
            "open": sub.get("open"), "high": sub.get("high"), "low": sub.get("low"),
            "close": sub["close"], "adj_close": sub.get("adj_close", sub["close"]),
            "volume": sub.get("volume"),
        })
        prices.append(df)
        if "stock_splits" in sub:
            s = sub[sub["stock_splits"].fillna(0) > 0]
            if not s.empty:
                sidx = pd.to_datetime(s.index)
                if getattr(sidx, "tz", None) is not None:
                    sidx = sidx.tz_localize(None)
                splits.append(pd.DataFrame({"ticker": t, "date": sidx.date, "action": "split",
                                            "value": s["stock_splits"].astype(float).values, "source": "yfinance"}))
    p = pd.concat(prices, ignore_index=True) if prices else pd.DataFrame()
    if not p.empty:
        p = drop_incomplete_session(p)
        p["source"] = "yfinance"
        for c in ("open", "high", "low", "close", "adj_close", "volume"):
            p[c] = pd.to_numeric(p[c], errors="coerce").astype(float)
        p = p[(p["close"] > 0)]
    sp = pd.concat(splits, ignore_index=True) if splits else pd.DataFrame()
    return p, sp


class PriceCollector:
    def __init__(self, db_path: Path, raw_dir: Path, batch_size: int = 50) -> None:
        self.db_path = Path(db_path)
        self.raw_dir = Path(raw_dir) / "prices"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.batch_size = batch_size

    def last_dates(self, table: str = "daily_prices") -> dict[str, date]:
        with connect(self.db_path, read_only=True) as con:
            df = con.execute(f"SELECT ticker, MAX(date) AS d FROM {table} GROUP BY ticker").df()
        return {r.ticker: pd.Timestamp(r.d).date() for r in df.itertuples()} if not df.empty else {}

    def download(self, tickers: list[str], start: date, end: date | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        yf = _yf()
        end = end or (date.today() + timedelta(days=1))
        raw = yf.download(tickers, start=start.isoformat(), end=end.isoformat(), auto_adjust=False,
                          actions=True, progress=False, group_by="ticker", threads=True)
        if raw is not None and not raw.empty:
            try:
                fn = self.raw_dir / f"batch_{utcnow_naive():%Y%m%dT%H%M%S%f}.parquet"
                flat = raw.copy()
                flat.columns = ["|".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in flat.columns]
                flat.to_parquet(fn)
            except Exception as e:  # raw persistence is best-effort
                log.debug("raw parquet write failed: %s", e)
        return normalize_yf_frame(raw, tickers)

    def update(self, tickers: Iterable[str], history_start: str = "2005-01-01", table: str = "daily_prices",
               progress_cb=None) -> dict[str, int]:
        tickers = sorted({t for t in tickers if t})
        last = self.last_dates(table)
        # group tickers by the start date they need so each batch is one request
        groups: dict[date, list[str]] = {}
        default_start = pd.Timestamp(history_start).date()
        for t in tickers:
            st = (last[t] - timedelta(days=5)) if t in last else default_start
            groups.setdefault(st, []).append(t)
        stats = {"tickers": len(tickers), "rows": 0, "failed": 0, "splits": 0}
        done = 0
        for st, tks in sorted(groups.items()):
            for i in range(0, len(tks), self.batch_size):
                batch = tks[i:i + self.batch_size]
                try:
                    prices, splits = self.download(batch, st)
                except Exception as e:
                    log.warning("price download failed for batch starting %s: %s", batch[:3], e)
                    stats["failed"] += len(batch)
                    continue
                got = set(prices["ticker"].unique()) if not prices.empty else set()
                stats["failed"] += len(set(batch) - got)
                with connect(self.db_path) as con:
                    stats["rows"] += upsert_df(con, table, prices, ["ticker", "date"])
                    if not splits.empty and table == "daily_prices":
                        stats["splits"] += upsert_df(con, "corporate_actions", splits, ["ticker", "date", "action"])
                done += len(batch)
                if progress_cb:
                    progress_cb(done, len(tickers))
        log.info("price update %s: %s", table, stats)
        return stats

    def latest_closes(self, tickers: list[str], days: int = 7) -> pd.DataFrame:
        """Cheap recent-close download used for the market-cap screen (not stored)."""
        out = []
        start = date.today() - timedelta(days=days)
        for i in range(0, len(tickers), 200):
            batch = tickers[i:i + 200]
            try:
                p, _ = self.download(batch, start)
            except Exception as e:
                log.warning("screen download failed: %s", e)
                continue
            if not p.empty:
                p = p.sort_values("date").groupby("ticker").tail(5)
                agg = p.groupby("ticker").agg(close=("close", "last"),
                                              dollar_volume=("close", lambda s: np.nan))
                dv = (p["close"] * p["volume"]).groupby(p["ticker"]).mean()
                agg["dollar_volume"] = dv
                out.append(agg.reset_index())
        return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["ticker", "close", "dollar_volume"])
