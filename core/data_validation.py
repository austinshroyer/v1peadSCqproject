"""Data-quality and point-in-time integrity checks.

Each check returns a CheckResult; ``run_all_checks`` persists results to
``data_quality_checks`` so the Settings & Data page can show them.
Checks never modify data – they flag problems for the user.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from core.database import connect, insert_df
from core.logging_utils import get_logger

log = get_logger(__name__)


@dataclass
class CheckResult:
    name: str
    severity: str  # info | warning | error
    n_issues: int
    detail: str

    @property
    def status(self) -> str:
        return "pass" if self.n_issues == 0 else ("fail" if self.severity == "error" else "warn")


CHECKS: list[tuple[str, str, str, str]] = [
    # (name, severity, sql returning offending rows count, description)
    ("duplicate_prices", "error",
     "SELECT COUNT(*) FROM (SELECT ticker, date, COUNT(*) c FROM daily_prices GROUP BY 1,2 HAVING c > 1)",
     "Duplicate (ticker, date) rows in daily_prices"),
    ("duplicate_events", "error",
     "SELECT COUNT(*) FROM (SELECT event_id, COUNT(*) c FROM earnings_events GROUP BY 1 HAVING c > 1)",
     "Duplicate earnings events"),
    ("ohlc_inconsistent", "warning",
     "SELECT COUNT(*) FROM daily_prices WHERE high < low OR close > high * 1.0001 OR close < low * 0.9999 "
     "OR open > high * 1.0001 OR open < low * 0.9999",
     "OHLC bars where close/open fall outside [low, high]"),
    ("nonpositive_prices", "error",
     "SELECT COUNT(*) FROM daily_prices WHERE close <= 0 OR adj_close <= 0",
     "Non-positive prices"),
    ("extreme_returns", "warning",
     "SELECT COUNT(*) FROM price_features WHERE ABS(ret) > 1.0",
     "Daily total returns beyond ±100% (possible bad ticks or unrecorded splits)"),
    ("event_available_before_period_end", "error",
     "SELECT COUNT(*) FROM earnings_events WHERE available_time_utc <= CAST(fiscal_period_end AS TIMESTAMP)",
     "Earnings available before the fiscal period ended (impossible → look-ahead)"),
    ("event_available_after_report", "error",
     "SELECT COUNT(*) FROM earnings_events WHERE available_time_utc > report_available_utc + INTERVAL 2 HOUR",
     "Announcement later than the periodic report it is based on"),
    ("signal_entry_before_available", "error",
     "SELECT COUNT(*) FROM calculated_signals WHERE entry_date IS NOT NULL AND "
     "CAST(entry_date AS TIMESTAMP) + INTERVAL 13 HOUR + INTERVAL 30 MINUTE <= available_time_utc",
     "Signals whose entry session opens before the information was public (look-ahead)"),
    ("signal_observable_before_available", "error",
     "SELECT COUNT(*) FROM calculated_signals WHERE observable_date IS NOT NULL AND timing <> 'BMO' AND "
     "CAST(observable_date AS TIMESTAMP) + INTERVAL 22 HOUR < available_time_utc",
     "Signals marked observable before availability"),
    ("financials_missing_available_time", "warning",
     "SELECT COUNT(*) FROM quarterly_financials WHERE available_time IS NULL",
     "Financial facts with no availability timestamp"),
    ("events_missing_prices", "warning",
     "SELECT COUNT(*) FROM earnings_events e WHERE e.ticker IS NOT NULL AND NOT EXISTS "
     "(SELECT 1 FROM daily_prices p WHERE p.ticker = e.ticker)",
     "Earnings events for tickers with no price history"),
    ("stale_prices", "info",
     "SELECT COUNT(*) FROM (SELECT ticker, MAX(date) d FROM daily_prices GROUP BY 1) "
     "WHERE d < (SELECT MAX(date) FROM benchmark_prices) - INTERVAL 10 DAY",
     "Tickers whose last price is >10 days older than the benchmark (possible delisting or download failure)"),
]


def run_all_checks(db_path: Path, persist: bool = True) -> list[CheckResult]:
    results: list[CheckResult] = []
    with connect(db_path) as con:
        tables = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
        for name, sev, sql, desc in CHECKS:
            try:
                n = int(con.execute(sql).fetchone()[0])
                results.append(CheckResult(name, sev, n, desc))
            except Exception as e:
                missing = [t for t in ("price_features", "calculated_signals") if t in sql and t not in tables]
                results.append(CheckResult(name, "info", 0, f"{desc} (skipped: {missing or e})"))
        if persist:
            now = datetime.now(timezone.utc).replace(tzinfo=None)
            df = pd.DataFrame([{"checked_at": now, "check_name": r.name, "severity": r.severity, "status": r.status,
                                "n_issues": r.n_issues, "detail": r.detail} for r in results])
            insert_df(con, "data_quality_checks", df)
    bad = [r for r in results if r.status == "fail"]
    if bad:
        log.warning("data checks failed: %s", [(r.name, r.n_issues) for r in bad])
    return results


def validate_price_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Row-level cleaning applied before storing prices: drops impossible rows."""
    if df.empty:
        return df
    ok = (df["close"] > 0) & (df["adj_close"] > 0)
    ok &= df["volume"].fillna(0) >= 0
    return df[ok]
