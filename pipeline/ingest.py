"""Shared ingestion steps used by both the live SEC pipeline and demo mode.

Keeping these in one place guarantees demo data flows through exactly the same
parsers, event builder and feature builder as real data.
"""
from __future__ import annotations

import uuid
from pathlib import Path

import pandas as pd

from core.database import connect, set_meta, upsert_df
from core.earnings import build_events_for_company
from core.features import rebuild_price_features
from core.logging_utils import get_logger

log = get_logger(__name__)


def rebuild_earnings_events(db_path: Path, ciks: list[int] | None = None, is_demo: bool = False) -> int:
    """(Re)build earnings_events for the given CIKs (all if None). Idempotent."""
    with connect(db_path, read_only=True) as con:
        comp = con.execute("SELECT cik, ticker, name FROM companies").df()
        if ciks is not None:
            comp = comp[comp["cik"].isin(ciks)]
        if comp.empty:
            return 0
        con.register("_c", comp[["cik"]])
        filings = con.execute("SELECT f.* FROM sec_filings f JOIN _c USING (cik)").df()
        qf = con.execute("""SELECT q.* FROM quarterly_financials q JOIN _c USING (cik)
                            WHERE q.metric IN ('eps_diluted','eps_basic','revenue','net_income')""").df()
        con.unregister("_c")
    out = []
    fg = dict(tuple(filings.groupby("cik"))) if not filings.empty else {}
    qg = dict(tuple(qf.groupby("cik"))) if not qf.empty else {}
    for r in comp.itertuples():
        q = qg.get(r.cik)
        if q is None or q.empty:
            continue
        ev = build_events_for_company(r.cik, r.ticker, r.name, fg.get(r.cik, pd.DataFrame()), q)
        if not ev.empty:
            out.append(ev)
    if not out:
        return 0
    events = pd.concat(out, ignore_index=True)
    events["is_demo"] = is_demo
    events["announcement_tz"] = "America/New_York"
    loc = pd.to_datetime(events["available_time_utc"]).dt.tz_localize("UTC").dt.tz_convert("America/New_York")
    events["announcement_local"] = loc.dt.strftime("%Y-%m-%d %H:%M:%S %Z")
    with connect(db_path) as con:
        n = upsert_df(con, "earnings_events", events, ["event_id"])
        bump_data_version(con)
    log.info("earnings events rebuilt: %d", n)
    return n


def bump_data_version(con) -> None:
    set_meta(con, "data_version", uuid.uuid4().hex[:12])


def refresh_processed(db_path: Path) -> int:
    n = rebuild_price_features(db_path)
    with connect(db_path) as con:
        bump_data_version(con)
    return n
