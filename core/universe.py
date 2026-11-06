"""Investable-universe construction.

Filters (configurable through StrategyConfig):
  * US-listed common stock filing 10-Qs (excludes ADRs/foreign private issuers,
    SPACs/blank checks, ETFs/funds/trusts)
  * $50M ≤ market cap ≤ $2B          (point-in-time where possible)
  * raw (split-unadjusted) price ≥ $3
  * 20-day average dollar volume ≥ $500k

Market-cap point-in-time logic
------------------------------
mcap(t) = raw_close(t) × shares(t), where shares(t) is the latest cover-page
share count (dei:EntityCommonStockSharesOutstanding) whose *filing date* is
before t, adjusted for any splits between that share-count date and t.

``universe_mode``:
  * ``strict``      – an event without a point-in-time share count is excluded.
  * ``approximate`` – falls back to the earliest later-reported share count
    (look-ahead on share count only; flagged ``mcap_source='approx_future_shares'``).

Security-type classification (ADR/SPAC/fund) uses *current* SEC metadata and
is therefore not point-in-time; this is disclosed throughout the UI.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

# SIC → sector (approximate, derived from SIC divisions/major groups; NOT GICS)
_SIC_SECTORS: list[tuple[int, int, str]] = [
    (100, 999, "Agriculture"),
    (1000, 1499, "Materials & Mining"),
    (1300, 1399, "Energy"),
    (1500, 1799, "Industrials"),
    (2000, 2199, "Consumer Staples"),
    (2200, 2399, "Consumer Discretionary"),
    (2400, 2799, "Materials & Mining"),
    (2800, 2829, "Materials & Mining"),
    (2830, 2836, "Health Care"),
    (2837, 2899, "Materials & Mining"),
    (2900, 2999, "Energy"),
    (3000, 3299, "Materials & Mining"),
    (3300, 3499, "Industrials"),
    (3500, 3569, "Industrials"),
    (3570, 3579, "Technology"),
    (3580, 3659, "Industrials"),
    (3660, 3699, "Technology"),
    (3700, 3799, "Industrials"),
    (3800, 3839, "Technology"),
    (3840, 3859, "Health Care"),
    (3860, 3999, "Consumer Discretionary"),
    (4000, 4799, "Industrials"),
    (4800, 4899, "Communication"),
    (4900, 4999, "Utilities"),
    (5000, 5199, "Industrials"),
    (5200, 5999, "Consumer Discretionary"),
    (6000, 6199, "Financials"),
    (6200, 6411, "Financials"),
    (6500, 6553, "Real Estate"),
    (6700, 6799, "Financials"),
    (6798, 6798, "Real Estate"),
    (7000, 7299, "Consumer Discretionary"),
    (7300, 7369, "Industrials"),
    (7370, 7379, "Technology"),
    (7380, 7799, "Industrials"),
    (7800, 7999, "Communication"),
    (8000, 8099, "Health Care"),
    (8100, 8999, "Industrials"),
]

MCAP_BUCKETS = [(0, 300e6, "micro (<$300M)"), (300e6, 1e9, "small ($300M-$1B)"), (1e9, np.inf, "upper ($1B-$2B+)")]


def sic_to_sector(sic: int | None) -> str:
    if sic is None or (isinstance(sic, float) and np.isnan(sic)):
        return "Unknown"
    sic = int(sic)
    match = "Unknown"
    best_width = 10**9
    for lo, hi, name in _SIC_SECTORS:  # most specific (narrowest) range wins
        if lo <= sic <= hi and (hi - lo) < best_width:
            match, best_width = name, hi - lo
    return match


def mcap_bucket(mcap: float | None) -> str:
    if mcap is None or not np.isfinite(mcap):
        return "unknown"
    for lo, hi, name in MCAP_BUCKETS:
        if lo <= mcap < hi:
            return name
    return "unknown"


_FUND_WORDS = ("ETF", " FUND", "TRUST SERIES", "INDEX", "ISHARES", "PROSHARES", "SPDR")


def classify_company(company: dict, forms: Iterable[str]) -> dict:
    """Security-type flags from current SEC metadata (not point-in-time)."""
    forms = set(forms)
    name = (company.get("name") or "").upper()
    sic = company.get("sic")
    entity_type = (company.get("entity_type") or "").lower()
    files_10q = bool(forms & {"10-Q", "10-K"})
    is_adr = bool(forms & {"20-F", "40-F", "6-K", "20-F/A"}) and not files_10q
    is_spac = sic == 6770 or ("ACQUISITION CORP" in name and sic in (None, 6770, 6799))
    is_fund = (sic in (6221, 6722, 6726)) or any(w in name for w in _FUND_WORDS) \
        or entity_type == "investment"
    reasons = []
    if not files_10q:
        reasons.append("no 10-Q/10-K filings (foreign private issuer, fund, or non-reporting)")
    if is_adr:
        reasons.append("ADR / foreign private issuer")
    if is_spac:
        reasons.append("SPAC / blank check")
    if is_fund:
        reasons.append("fund / ETF / trust vehicle")
    exch = company.get("exchange")
    if exch is not None and exch not in ("Nasdaq", "NYSE", "NYSE American", "NYSE MKT", "CBOE"):
        reasons.append(f"exchange {exch} not a US national exchange")
    return {"is_adr": is_adr, "is_spac": bool(is_spac), "is_fund": bool(is_fund), "files_10q": files_10q,
            "exclusion_reason": "; ".join(reasons) if reasons else None}


# --------------------------------------------------------------------------
# Point-in-time market cap
# --------------------------------------------------------------------------
def pit_shares(shares: pd.DataFrame, cik: int, when: pd.Timestamp, mode: str = "approximate") -> tuple[float | None, str, pd.Timestamp | None]:
    """Latest share count filed strictly before `when`.

    Returns (shares, source, share_count_date).
    """
    s = shares[shares["cik"] == cik] if "cik" in shares else shares
    if s.empty:
        return None, "missing", None
    when = pd.Timestamp(when)
    known = s[pd.to_datetime(s["filed_date"]) < when]
    if not known.empty:
        r = known.sort_values(["filed_date", "as_of_date"]).iloc[-1]
        return float(r["shares"]), "pit", pd.Timestamp(r["as_of_date"])
    if mode == "approximate":
        r = s.sort_values(["filed_date", "as_of_date"]).iloc[0]
        return float(r["shares"]), "approx_future_shares", pd.Timestamp(r["as_of_date"])
    return None, "missing", None


def attach_pit_market_cap(events: pd.DataFrame, shares: pd.DataFrame, feats_at: pd.DataFrame,
                          splits: pd.DataFrame | None, mode: str) -> pd.DataFrame:
    """Vectorised PIT market cap at each event's decision date.

    events  : columns [event_id, cik, ticker, decision_date]
    shares  : shares_outstanding rows
    feats_at: per event [event_id, raw_close] at decision date
    splits  : corporate_actions split rows [ticker, date, value] used to adjust
              shares from the share-count date to the decision date.
    """
    ev = events.merge(feats_at, on="event_id", how="left")
    ev = ev.sort_values("decision_date")
    sh = shares.copy()
    if sh.empty:
        ev["shares"] = np.nan
        ev["mcap_source"] = "missing"
        ev["market_cap"] = np.nan
        return ev
    sh["filed_ts"] = pd.to_datetime(sh["filed_date"]) + pd.Timedelta(days=1)  # usable the day after filing
    sh = sh.sort_values("filed_ts")
    ev["decision_ts"] = pd.to_datetime(ev["decision_date"])
    pit = pd.merge_asof(ev[["event_id", "cik", "decision_ts"]].sort_values("decision_ts"),
                        sh[["cik", "filed_ts", "shares", "as_of_date"]],
                        left_on="decision_ts", right_on="filed_ts", by="cik", direction="backward")
    pit["mcap_source"] = np.where(pit["shares"].notna(), "pit", "missing")
    if mode == "approximate":
        first = sh.sort_values("filed_ts").drop_duplicates("cik", keep="first")[["cik", "shares", "as_of_date"]]
        first = first.rename(columns={"shares": "shares_first", "as_of_date": "as_of_first"})
        pit = pit.merge(first, on="cik", how="left")
        miss = pit["shares"].isna() & pit["shares_first"].notna()
        pit.loc[miss, "shares"] = pit.loc[miss, "shares_first"]
        pit.loc[miss, "as_of_date"] = pit.loc[miss, "as_of_first"]
        pit.loc[miss, "mcap_source"] = "approx_future_shares"
        pit = pit.drop(columns=["shares_first", "as_of_first"])
    ev = ev.merge(pit[["event_id", "shares", "as_of_date", "mcap_source"]], on="event_id", how="left")
    # split adjustment: shares reported at date a, used at decision date b →
    # multiply by every split ratio with ex-date in (a, b]
    adj = np.zeros(len(ev))
    if splits is not None and not splits.empty:
        sp = splits[splits["value"] > 0][["ticker", "date", "value"]].copy()
        sp["date"] = pd.to_datetime(sp["date"])
        m = ev[["event_id", "ticker", "as_of_date", "decision_ts"]].merge(sp, on="ticker", how="inner")
        m = m[(m["date"] > pd.to_datetime(m["as_of_date"])) & (m["date"] <= m["decision_ts"])]
        if not m.empty:
            lnr = np.log(m["value"]).groupby(m["event_id"]).sum()
            adj = ev["event_id"].map(lnr).fillna(0.0).to_numpy()
    ev["shares_adj"] = ev["shares"] * np.exp(adj)
    ev["market_cap"] = ev["raw_close"] * ev["shares_adj"]
    return ev


def universe_flags(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """Add pass/fail columns given market_cap, raw_close/price, adv20, type flags."""
    out = df.copy()
    price = out["price"] if "price" in out else out["raw_close"]
    out["passes_mcap"] = out["market_cap"].between(cfg.min_market_cap, cfg.max_market_cap)
    out["passes_price"] = price >= cfg.min_price
    out["passes_adv"] = out["adv20"] >= cfg.min_adv_dollars
    if "type_ok" in out:
        out["passes_type"] = out["type_ok"].fillna(False).astype(bool)
    else:
        out["passes_type"] = True
    out["in_universe"] = out[["passes_mcap", "passes_price", "passes_adv", "passes_type"]].fillna(False).all(axis=1)
    parts = pd.DataFrame(index=out.index)
    parts["t"] = np.where(~out["passes_type"].astype(bool), "security type", "")
    parts["m"] = np.where(~out["passes_mcap"].astype(bool),
                          np.where(out["market_cap"].notna(), "market cap", "market cap unavailable"), "")
    parts["p"] = np.where(~out["passes_price"].fillna(False).astype(bool), "price < min", "")
    parts["a"] = np.where(~out["passes_adv"].fillna(False).astype(bool), "ADV < min", "")
    joined = parts.apply(lambda r: ", ".join([x for x in r if x]), axis=1) if len(parts) else pd.Series(dtype=str)
    out["exclusion"] = joined.replace("", None) if len(parts) else None
    return out
