"""In-memory market panel used by the simulation step (backtest + paper).

Loads ``price_features`` for a set of tickers/dates into wide numpy arrays so
per-session lookups are O(1). The panel is the only market-data interface the
strategy, execution and accounting code use – backtest and paper trading load
it from the same table with the same code.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from core.database import connect

FIELDS = ["open", "high", "low", "close", "adj_close", "adj_factor", "volume", "raw_close", "adv20", "vol60",
          "cs_spread20"]


@dataclass
class Bar:
    open: float
    high: float
    low: float
    close: float
    adj_close: float
    adj_factor: float
    volume: float


class MarketPanel:
    def __init__(self, frames: dict[str, pd.DataFrame], bench: pd.Series) -> None:
        any_f = next(iter(frames.values()))
        self.dates = pd.DatetimeIndex(any_f.index)
        self.tickers = list(any_f.columns)
        self._d = {d: i for i, d in enumerate(self.dates)}
        self._t = {t: j for j, t in enumerate(self.tickers)}
        self.arr = {k: v.to_numpy(dtype=float) for k, v in frames.items()}
        self.bench = bench.reindex(self.dates)
        # last date with a close, per ticker (for delisting detection)
        close = self.arr["close"]
        has = np.isfinite(close)
        last_idx = np.where(has.any(axis=0), len(self.dates) - 1 - np.argmax(has[::-1], axis=0), -1)
        self._last = {t: (self.dates[i] if i >= 0 else None) for t, i in zip(self.tickers, last_idx)}

    # ---- construction --------------------------------------------------
    @classmethod
    def load(cls, db_path: Path, tickers: list[str], start, end, benchmark: str = "IWM") -> "MarketPanel":
        tickers = sorted(set(tickers))
        with connect(db_path, read_only=True) as con:
            bench = con.execute("SELECT date, adj_close FROM benchmark_prices WHERE ticker = ? AND date BETWEEN ? AND ? "
                                "ORDER BY date", [benchmark, pd.Timestamp(start).date(), pd.Timestamp(end).date()]).df()
            if tickers:
                con.register("_tk", pd.DataFrame({"ticker": tickers}))
                df = con.execute(f"""SELECT ticker, date, {', '.join(FIELDS)} FROM price_features
                                    JOIN _tk USING (ticker) WHERE date BETWEEN ? AND ?""",
                                 [pd.Timestamp(start).date(), pd.Timestamp(end).date()]).df()
                con.unregister("_tk")
            else:
                df = pd.DataFrame(columns=["ticker", "date"] + FIELDS)
        bench["date"] = pd.to_datetime(bench["date"])
        dates = pd.DatetimeIndex(sorted(set(bench["date"]) | set(pd.to_datetime(df["date"]))))
        df["date"] = pd.to_datetime(df["date"])
        frames = {}
        for f in FIELDS:
            if df.empty:
                frames[f] = pd.DataFrame(index=dates, columns=tickers or ["_none"], dtype=float)
            else:
                w = df.pivot(index="date", columns="ticker", values=f).reindex(index=dates, columns=tickers)
                frames[f] = w.astype(float)
        return cls(frames, bench.set_index("date")["adj_close"])

    # ---- lookups ---------------------------------------------------------
    def _ij(self, ticker: str, date) -> tuple[int, int] | None:
        i = self._d.get(pd.Timestamp(date))
        j = self._t.get(ticker)
        if i is None or j is None:
            return None
        return i, j

    def get(self, field: str, ticker: str, date) -> float:
        ij = self._ij(ticker, date)
        if ij is None:
            return float("nan")
        return float(self.arr[field][ij])

    def bar(self, ticker: str, date) -> Bar | None:
        ij = self._ij(ticker, date)
        if ij is None:
            return None
        i, j = ij
        c = self.arr["close"][i, j]
        o = self.arr["open"][i, j]
        if not np.isfinite(c) or c <= 0:
            return None
        af = self.arr["adj_factor"][i, j]
        return Bar(open=float(o) if np.isfinite(o) and o > 0 else float(c), high=float(self.arr["high"][i, j]),
                   low=float(self.arr["low"][i, j]), close=float(c),
                   adj_close=float(self.arr["adj_close"][i, j]),
                   adj_factor=float(af) if np.isfinite(af) and af > 0 else 1.0,
                   volume=float(self.arr["volume"][i, j]))

    def last_valid(self, field: str, ticker: str, date, max_lag: int = 5) -> float:
        """Most recent finite value at or before `date` (≤ max_lag sessions old)."""
        i = self._d.get(pd.Timestamp(date))
        j = self._t.get(ticker)
        if i is None or j is None:
            return float("nan")
        col = self.arr[field][max(0, i - max_lag):i + 1, j]
        ok = np.where(np.isfinite(col))[0]
        return float(col[ok[-1]]) if len(ok) else float("nan")

    def last_date(self, ticker: str):
        return self._last.get(ticker)

    def bench_value(self, date) -> float:
        v = self.bench.get(pd.Timestamp(date), np.nan)
        return float(v) if pd.notna(v) else float("nan")
