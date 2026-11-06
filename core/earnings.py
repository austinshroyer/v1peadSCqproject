"""Earnings data: XBRL quarterisation, event construction, and SUE.

Point-in-time principles implemented here
-----------------------------------------
1. Every reported version of a quarterly value is kept with the accession and
   time it became public. ``as_of_series`` reconstructs the history *as it was
   known* at any timestamp (restatements filed later are invisible before
   they were filed).
2. An earnings event's ``available_time`` is the EDGAR acceptance timestamp of
   the first public disclosure we can observe:
     * the earliest 8-K with Item 2.02 (Results of Operations) after the
       quarter end and on/before the periodic report, else
     * the 10-Q/10-K acceptance itself.
   Press releases often cross the newswire minutes before the 8-K is accepted,
   so this is a *conservative* (never-early) timestamp.
3. The EPS value attached to an 8-K-dated event comes from the subsequent
   10-Q/10-K XBRL (press releases are not XBRL-tagged). This assumes the
   announced EPS equals the first-filed periodic-report EPS – true in the vast
   majority of cases; the lag is recorded in ``eps_source_lag_days`` and
   flagged ``eps_from_periodic_report``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# metric → ordered list of (taxonomy, tag, unit); earlier tags take priority
METRIC_TAGS: dict[str, list[tuple[str, str, str]]] = {
    "eps_diluted": [("us-gaap", "EarningsPerShareDiluted", "USD/shares"),
                    ("us-gaap", "EarningsPerShareBasicAndDiluted", "USD/shares")],
    "eps_basic": [("us-gaap", "EarningsPerShareBasic", "USD/shares"),
                  ("us-gaap", "EarningsPerShareBasicAndDiluted", "USD/shares")],
    "revenue": [("us-gaap", "Revenues", "USD"),
                ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax", "USD"),
                ("us-gaap", "RevenueFromContractWithCustomerIncludingAssessedTax", "USD"),
                ("us-gaap", "SalesRevenueNet", "USD"),
                ("us-gaap", "SalesRevenueGoodsNet", "USD"),
                ("us-gaap", "RevenuesNetOfInterestExpense", "USD")],
    "net_income": [("us-gaap", "NetIncomeLoss", "USD"), ("us-gaap", "ProfitLoss", "USD")],
    "gross_profit": [("us-gaap", "GrossProfit", "USD")],
    "cost_of_revenue": [("us-gaap", "CostOfRevenue", "USD"), ("us-gaap", "CostOfGoodsAndServicesSold", "USD")],
    "operating_cash_flow": [("us-gaap", "NetCashProvidedByUsedInOperatingActivities", "USD"),
                            ("us-gaap", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations", "USD")],
    "total_assets": [("us-gaap", "Assets", "USD")],
    "diluted_shares": [("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding", "shares")],
}

QUARTER_MIN_DAYS, QUARTER_MAX_DAYS = 70, 110
QUARTER_DAYS = 91.3125


# --------------------------------------------------------------------------
# XBRL → quarterly values (all versions)
# --------------------------------------------------------------------------
def quarterize_facts(df: pd.DataFrame, instant: bool = False) -> pd.DataFrame:
    """Convert raw companyfacts rows (one tag/unit) to quarterly values.

    Input columns: start (opt), end, val, accn, form, filed, fy, fp.
    Output: period_start, period_end, value, accession, form, filed_date,
            fiscal_year, fiscal_period, derived, derivation.

    * 70–110 day durations are used directly.
    * Year-to-date values (6M/9M/12M) are differenced against the prior
      cumulative value with the same start date that was *already public* when
      the later filing was made, e.g. Q4 = FY − 9M YTD (flagged derived).
    """
    d = df.copy()
    d["end"] = pd.to_datetime(d["end"], errors="coerce")
    d["filed"] = pd.to_datetime(d["filed"], errors="coerce")
    d = d.dropna(subset=["end", "filed", "val"])
    base_cols = {"accn": "accession", "form": "form", "fy": "fiscal_year", "fp": "fiscal_period"}
    for c in base_cols:
        if c not in d:
            d[c] = None
    if instant or "start" not in d:
        out = pd.DataFrame({
            "period_start": pd.NaT, "period_end": d["end"], "value": d["val"].astype(float),
            "accession": d["accn"], "form": d["form"], "filed_date": d["filed"],
            "fiscal_year": d["fy"], "fiscal_period": d["fp"], "derived": False, "derivation": None,
        })
        return _finish(out)
    d["start"] = pd.to_datetime(d["start"], errors="coerce")
    d = d.dropna(subset=["start"])
    d["dur"] = (d["end"] - d["start"]).dt.days
    d = d.drop_duplicates(["start", "end", "accn", "val"])

    direct = d[(d["dur"] >= QUARTER_MIN_DAYS) & (d["dur"] <= QUARTER_MAX_DAYS)]
    out_direct = pd.DataFrame({
        "period_start": direct["start"], "period_end": direct["end"], "value": direct["val"].astype(float),
        "accession": direct["accn"], "form": direct["form"], "filed_date": direct["filed"],
        "fiscal_year": direct["fy"], "fiscal_period": direct["fp"], "derived": False, "derivation": None,
    })

    ytd = d[(d["dur"] > QUARTER_MAX_DAYS) & (d["dur"] <= 380)]
    pool = d[(d["dur"] >= QUARTER_MIN_DAYS) & (d["dur"] <= 380)][["start", "end", "val", "filed"]].rename(
        columns={"end": "p_end", "val": "p_val", "filed": "p_filed"})
    derived_rows = []
    if not ytd.empty and not pool.empty:
        m = ytd.merge(pool, on="start", how="inner")
        gap = (m["end"] - m["p_end"]).dt.days
        m = m[(m["p_end"] < m["end"]) & (m["p_filed"] <= m["filed"]) & gap.between(QUARTER_MIN_DAYS, QUARTER_MAX_DAYS)]
        if not m.empty:
            # most recent prior end, then most recently filed version of it
            m = m.sort_values(["accn", "end", "p_end", "p_filed"]).drop_duplicates(["accn", "start", "end"], keep="last")
            derived_rows = pd.DataFrame({
                "period_start": m["p_end"] + pd.Timedelta(days=1), "period_end": m["end"],
                "value": m["val"].astype(float) - m["p_val"].astype(float),
                "accession": m["accn"], "form": m["form"], "filed_date": m["filed"],
                "fiscal_year": m["fy"], "fiscal_period": m["fp"], "derived": True,
                "derivation": "YTD(" + m["start"].dt.strftime("%Y-%m-%d") + "→" + m["end"].dt.strftime("%Y-%m-%d")
                              + ") − YTD(→" + m["p_end"].dt.strftime("%Y-%m-%d") + ")",
            })
    parts = [out_direct] + ([derived_rows] if isinstance(derived_rows, pd.DataFrame) and not derived_rows.empty else [])
    out = pd.concat(parts, ignore_index=True)
    # prefer a direct quarterly value over a derived one within the same filing
    out = out.sort_values(["period_end", "accession", "derived"]).drop_duplicates(["period_end", "accession"], keep="first")
    return _finish(out)


def _finish(out: pd.DataFrame) -> pd.DataFrame:
    out["period_end"] = pd.to_datetime(out["period_end"]).dt.date
    out["period_start"] = pd.to_datetime(out["period_start"]).dt.date
    out["filed_date"] = pd.to_datetime(out["filed_date"]).dt.date
    out["fiscal_year"] = pd.to_numeric(out["fiscal_year"], errors="coerce").astype("Int64")
    out["fiscal_period"] = out["fiscal_period"].astype("string")
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------
# Point-in-time series
# --------------------------------------------------------------------------
def quarter_number(period_end) -> int:
    """Calendar-quarter index robust to 52/53-week fiscal calendars."""
    days = (pd.Timestamp(period_end) - pd.Timestamp("2000-01-01")).days
    return int(round(days / QUARTER_DAYS))


def as_of_series(versions: pd.DataFrame, as_of: pd.Timestamp, strict: bool = True) -> pd.Series:
    """Latest known value per period_end among versions public before `as_of`.

    versions: rows of one company/metric with period_end, value, available_time.
    Returns a Series indexed by quarter number (int).
    """
    if versions.empty:
        return pd.Series(dtype=float)
    avail = pd.to_datetime(versions["available_time"])
    as_of = pd.Timestamp(as_of)
    known = versions[(avail < as_of) if strict else (avail <= as_of)]
    if known.empty:
        return pd.Series(dtype=float)
    known = known.sort_values(["period_end", "available_time"]).drop_duplicates("period_end", keep="last")
    qn = known["period_end"].map(quarter_number)
    s = pd.Series(known["value"].to_numpy(dtype=float), index=qn.to_numpy())
    return s[~s.index.duplicated(keep="last")].sort_index()


# --------------------------------------------------------------------------
# SUE
# --------------------------------------------------------------------------
@dataclass
class SUEResult:
    sue_raw: float
    expected_eps: float
    eps_yago: float
    sigma: float
    drift: float
    n_obs: int
    flag: str | None


def compute_sue(history: pd.Series, current_q: int, current_eps: float, window: int = 8,
                min_obs: int = 6, sigma_floor: float = 0.01) -> SUEResult:
    """Seasonal random walk with drift.

    E[EPS_q] = EPS_{q-4} + mean(ΔEPS over the previous `window` quarters)
    SUE_q    = (EPS_q − E[EPS_q]) / σ(ΔEPS over the previous `window` quarters)
    where ΔEPS_j = EPS_j − EPS_{j−4}. Only quarters strictly before q are used
    for drift and dispersion. `history` must contain only values known at the
    announcement time (see ``as_of_series``) and must not include quarter q.
    """
    nan = float("nan")
    if current_eps is None or not np.isfinite(current_eps):
        return SUEResult(nan, nan, nan, nan, nan, 0, "missing_current_eps")
    h = history.drop(index=current_q, errors="ignore")
    eps_yago = h.get(current_q - 4, np.nan)
    if not np.isfinite(eps_yago):
        return SUEResult(nan, nan, nan, nan, nan, 0, "missing_eps_q-4")
    diffs = []
    for j in range(current_q - window, current_q):
        a, b = h.get(j, np.nan), h.get(j - 4, np.nan)
        if np.isfinite(a) and np.isfinite(b):
            diffs.append(a - b)
    n = len(diffs)
    if n < min_obs:
        return SUEResult(nan, nan, float(eps_yago), nan, nan, n, f"insufficient_history({n}<{min_obs})")
    diffs_arr = np.asarray(diffs, dtype=float)
    drift = float(diffs_arr.mean())
    sigma = float(diffs_arr.std(ddof=1)) if n > 1 else 0.0
    flag = None
    denom = sigma
    if not np.isfinite(sigma) or sigma < sigma_floor:
        denom = sigma_floor
        flag = "sigma_floored"
    expected = float(eps_yago) + drift
    sue = (float(current_eps) - expected) / denom
    if abs(current_eps) > 50 or abs(eps_yago) > 50:
        flag = (flag + ";" if flag else "") + "unusual_eps_magnitude"
    return SUEResult(float(sue), expected, float(eps_yago), sigma, drift, n, flag)


# --------------------------------------------------------------------------
# Event construction
# --------------------------------------------------------------------------
def choose_eps_metric(qf: pd.DataFrame) -> str:
    """Prefer diluted EPS unless its coverage is clearly worse than basic."""
    dil = qf[qf["metric"] == "eps_diluted"]["period_end"].nunique()
    bas = qf[qf["metric"] == "eps_basic"]["period_end"].nunique()
    if dil == 0 and bas == 0:
        return "eps_diluted"
    return "eps_diluted" if dil >= 0.7 * bas else "eps_basic"


def first_reported(versions: pd.DataFrame) -> pd.DataFrame:
    """Original (first public, non-amendment preferred) version per period_end."""
    v = versions.copy()
    v["is_amend"] = v["form"].astype(str).str.endswith("/A")
    v = v.sort_values(["period_end", "is_amend", "available_time"])
    return v.drop_duplicates("period_end", keep="first").drop(columns=["is_amend"])


def build_events_for_company(cik: int, ticker: str | None, name: str | None, filings: pd.DataFrame,
                             qf: pd.DataFrame, max_report_lag_days: int = 200) -> pd.DataFrame:
    """Construct one earnings event per fiscal quarter with a reported EPS."""
    cols = ["event_id", "cik", "ticker", "company_name", "fiscal_period_end", "fiscal_year", "fiscal_period",
            "form", "filing_date", "accession", "event_time_utc", "available_time_utc", "classification",
            "report_accession", "report_form", "report_available_utc", "eps", "eps_tag", "revenue", "net_income",
            "eps_source_lag_days", "source_url", "data_flags"]
    if qf.empty:
        return pd.DataFrame(columns=cols)
    metric = choose_eps_metric(qf)
    eps_v = qf[qf["metric"] == metric].copy()
    if eps_v.empty:
        return pd.DataFrame(columns=cols)
    eps_v["available_time"] = pd.to_datetime(eps_v["available_time"])
    first = first_reported(eps_v).sort_values("period_end")
    other = {}
    for m in ("revenue", "net_income"):
        mv = qf[qf["metric"] == m].copy()
        if not mv.empty:
            mv["available_time"] = pd.to_datetime(mv["available_time"])
            other[m] = first_reported(mv).set_index("period_end")["value"]

    f = filings.copy() if filings is not None else pd.DataFrame()
    eightk = pd.DataFrame()
    if not f.empty:
        f["acceptance_utc"] = pd.to_datetime(f["acceptance_utc"])
        eightk = f[(f["form"] == "8-K") & f["items"].astype(str).str.contains(r"\b2\.02\b", regex=True)]
        eightk = eightk.sort_values("acceptance_utc")
    used: set[str] = set()
    rows = []
    for _, p in first.iterrows():
        pe = pd.Timestamp(p["period_end"])
        rep_time = pd.Timestamp(p["available_time"])
        if (rep_time - pe).days > max_report_lag_days or rep_time <= pe:
            continue
        ann_time, ann_acc, ann_form, cls, url = rep_time, p["accession"], p["form"], "PERIODIC_REPORT", None
        flags = []
        if not eightk.empty:
            cand = eightk[(eightk["acceptance_utc"] > pe + pd.Timedelta(days=1))
                          & (eightk["acceptance_utc"] <= rep_time + pd.Timedelta(hours=1))
                          & (~eightk["accession"].isin(used))]
            if not cand.empty:
                k = cand.iloc[0]
                used.add(k["accession"])
                if k["acceptance_utc"] < rep_time:
                    ann_time, ann_acc, ann_form, cls = k["acceptance_utc"], k["accession"], "8-K", "8K_ITEM_2.02"
                    url = (f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{k['accession'].replace('-', '')}/"
                           f"{k.get('primary_document') or ''}")
                    flags.append("eps_from_periodic_report")
        if url is None:
            url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{str(p['accession']).replace('-', '')}/"
        if bool(p.get("derived")):
            flags.append("eps_derived_from_ytd")
        if metric == "eps_basic":
            flags.append("basic_eps_used")
        filing_date = None
        if not f.empty:
            fr = f[f["accession"] == ann_acc]
            if not fr.empty:
                filing_date = fr.iloc[0]["filing_date"]
        rows.append({
            "event_id": f"{int(cik)}-{pe:%Y%m%d}",
            "cik": int(cik), "ticker": ticker, "company_name": name,
            "fiscal_period_end": pe.date(), "fiscal_year": p.get("fiscal_year"), "fiscal_period": p.get("fiscal_period"),
            "form": ann_form, "filing_date": filing_date or ann_time.date(), "accession": ann_acc,
            "event_time_utc": ann_time, "available_time_utc": ann_time, "classification": cls,
            "report_accession": p["accession"], "report_form": p["form"], "report_available_utc": rep_time,
            "eps": float(p["value"]), "eps_tag": metric,
            "revenue": float(other["revenue"].get(p["period_end"], np.nan)) if "revenue" in other else np.nan,
            "net_income": float(other["net_income"].get(p["period_end"], np.nan)) if "net_income" in other else np.nan,
            "eps_source_lag_days": (rep_time - ann_time).total_seconds() / 86400.0,
            "source_url": url, "data_flags": ";".join(flags) if flags else None,
        })
    return pd.DataFrame(rows, columns=cols)
