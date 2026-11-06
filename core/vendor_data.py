"""Point-in-time use of vendor (FMP / CapEdge-vendor) data inside the signal engine.

Every function here is a no-op when the FMP tables are empty, so the system
behaves exactly as before for users without an FMP key.

PIT rules
---------
* Vendor earnings dates/estimates fetched today about PAST events are
  *reconstructed history*: they are attached for cross-checks and research
  features only. They override EDGAR timing solely when the user enables
  ``use_fmp_announcement_dates``, and only when the vendor date is earlier than
  EDGAR's; because the vendor gives no reliable time of day, availability is
  set to the END of the vendor date (20:00 New York) – conservative.
* Forward calendar rows are used to schedule exits only if their snapshot was
  fetched before the decision close (``fetched_at <= observable close``).
* FMP historical market cap is a fallback in *approximate* universe mode only.
"""
from __future__ import annotations

from datetime import datetime, time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NY = ZoneInfo("America/New_York")


def _table_exists(con, name: str) -> bool:
    return bool(con.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [name]).fetchone()[0])


def load_vendor(con) -> dict[str, pd.DataFrame]:
    out = {"earnings": pd.DataFrame(), "calendar": pd.DataFrame(), "mcap": pd.DataFrame()}
    if _table_exists(con, "fmp_earnings"):
        # latest snapshot per (symbol, date)
        out["earnings"] = con.execute("""
            SELECT * EXCLUDE (rn) FROM (
              SELECT *, ROW_NUMBER() OVER (PARTITION BY symbol, date ORDER BY snapshot_date DESC) rn FROM fmp_earnings)
            WHERE rn = 1""").df()
    if _table_exists(con, "fmp_earnings_calendar"):
        out["calendar"] = con.execute("SELECT symbol, date, snapshot_date, fetched_at FROM fmp_earnings_calendar").df()
    if _table_exists(con, "fmp_market_cap"):
        out["mcap"] = con.execute("SELECT symbol, date, market_cap FROM fmp_market_cap").df()
    return out


def match_vendor_earnings(ev: pd.DataFrame, fe: pd.DataFrame, tolerance_days: int = 5) -> pd.DataFrame:
    """Attach the vendor record closest to each EDGAR announcement date (±tolerance)."""
    cols = ["fmp_date", "fmp_date_diff_days", "fmp_eps_actual", "fmp_eps_estimated", "fmp_revenue_actual",
            "fmp_revenue_estimated", "fmp_report_time", "fmp_snapshot_date"]
    ev = ev.copy()
    for c in cols:
        ev[c] = np.nan if c not in ("fmp_date", "fmp_report_time", "fmp_snapshot_date") else None
    if fe is None or fe.empty or ev.empty:
        return ev
    loc_date = pd.to_datetime(ev["available_time_utc"]).dt.tz_localize("UTC").dt.tz_convert(NY).dt.tz_localize(None)\
        .dt.normalize()
    left = pd.DataFrame({"event_id": ev["event_id"], "ticker": ev["ticker"], "edgar_date": loc_date}).sort_values("edgar_date")
    right = fe.rename(columns={"symbol": "ticker"}).copy()
    right["fmp_date"] = pd.to_datetime(right["date"])
    right = right.sort_values("fmp_date")
    m = pd.merge_asof(left, right[["ticker", "fmp_date", "eps_actual", "eps_estimated", "revenue_actual",
                                   "revenue_estimated", "report_time", "snapshot_date"]],
                      left_on="edgar_date", right_on="fmp_date", by="ticker", direction="nearest",
                      tolerance=pd.Timedelta(days=tolerance_days))
    m = m.rename(columns={"eps_actual": "fmp_eps_actual", "eps_estimated": "fmp_eps_estimated",
                          "revenue_actual": "fmp_revenue_actual", "revenue_estimated": "fmp_revenue_estimated",
                          "report_time": "fmp_report_time", "snapshot_date": "fmp_snapshot_date"})
    m["fmp_date_diff_days"] = (m["fmp_date"] - m["edgar_date"]).dt.days
    ev = ev.drop(columns=cols).merge(m[["event_id"] + cols], on="event_id", how="left")
    return ev


def apply_vendor_dates(ev: pd.DataFrame) -> pd.DataFrame:
    """Opt-in: if the vendor date is EARLIER than EDGAR's, use end of the vendor date (20:00 New York)."""
    ev = ev.copy()
    earlier = ev["fmp_date"].notna() & (ev["fmp_date_diff_days"] < 0)
    if earlier.any():
        new = [pd.Timestamp(datetime.combine(d.date(), time(20, 0), tzinfo=NY)).tz_convert("UTC").tz_localize(None)
               for d in ev.loc[earlier, "fmp_date"]]
        ev.loc[earlier, "available_time_utc"] = new
        ev.loc[earlier, "data_flags"] = ev.loc[earlier, "data_flags"].fillna("").astype(str).str.strip(";") \
            .apply(lambda s: (s + ";" if s else "") + "announce_date_from_fmp")
    return ev


def calendar_projection(ev: pd.DataFrame, cal_snap: pd.DataFrame, close_utc_of) -> pd.DataFrame:
    """Use a forward-calendar date only if its snapshot was fetched before the decision close."""
    ev = ev.copy()
    ev["projected_source"] = np.where(ev["projected_next_earnings"].notna(), "own_history", None)
    if cal_snap is None or cal_snap.empty:
        return ev
    cs = cal_snap.copy()
    cs["date"] = pd.to_datetime(cs["date"])
    cs["fetched_at"] = pd.to_datetime(cs["fetched_at"])
    by = {t: g for t, g in cs.groupby("symbol")}
    for i, r in ev[ev["observable_date"].notna()].iterrows():
        g = by.get(r["ticker"])
        if g is None:
            continue
        decision_close = close_utc_of(r["observable_date"])
        floor = pd.Timestamp(r["day0"]) + pd.Timedelta(days=14) if pd.notna(r["day0"]) else r["observable_date"]
        ok = g[(g["fetched_at"] <= decision_close) & (g["date"] > floor)]
        if not ok.empty:
            ev.at[i, "projected_next_earnings"] = ok["date"].min()
            ev.at[i, "projected_source"] = "fmp_calendar_snapshot"
    return ev


def mcap_fallback(ev: pd.DataFrame, fm: pd.DataFrame, max_age_days: int = 7) -> pd.DataFrame:
    ev = ev.copy()
    if fm is None or fm.empty:
        return ev
    need = ev["mcap_source"].isin(["missing", "approx_future_shares"]) | ev["market_cap"].isna()
    need &= ev["decision_date"].notna()
    if not need.any():
        return ev
    left = ev.loc[need, ["event_id", "ticker", "decision_date"]].copy()
    left["decision_date"] = pd.to_datetime(left["decision_date"])
    right = fm.rename(columns={"symbol": "ticker"}).copy()
    right["date"] = pd.to_datetime(right["date"])
    m = pd.merge_asof(left.sort_values("decision_date"), right.sort_values("date"), left_on="decision_date",
                      right_on="date", by="ticker", direction="backward", tolerance=pd.Timedelta(days=max_age_days))
    m = m.dropna(subset=["market_cap"]).set_index("event_id")
    if m.empty:
        return ev
    idx = ev["event_id"].isin(m.index)
    ev.loc[idx, "market_cap"] = ev.loc[idx, "event_id"].map(m["market_cap"])
    ev.loc[idx, "mcap_source"] = "fmp_historical"
    return ev
