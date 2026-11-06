"""Candidate-feature library for the AI research layer.

Every feature is computed per earnings event using only information public at
(or before) that event's observable close – the same point-in-time contract
as the core signals. Features whose data the system does not have are
registered as NOT implementable with an explicit reason; nothing is
fabricated.

``FEATURES[key].fn(ctx) -> pd.Series`` indexed by event_id.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from core.database import connect
from core.earnings import compute_sue, quarter_number


@dataclass
class FeatureContext:
    db_path: Path
    events: pd.DataFrame  # output of core.signals.build_signals (base + standardised columns)
    _cache: dict | None = None

    def cache(self) -> dict:
        if self._cache is None:
            self._cache = {}
        return self._cache

    def financial_versions(self, metric: str) -> pd.DataFrame:
        c = self.cache()
        if metric not in c:
            with connect(self.db_path, read_only=True) as con:
                df = con.execute("SELECT cik, period_end, value, available_time, form FROM quarterly_financials "
                                 "WHERE metric = ?", [metric]).df()
            df["available_time"] = pd.to_datetime(df["available_time"])
            df["qn"] = [quarter_number(p) for p in df["period_end"]]
            c[metric] = df
        return c[metric]


@dataclass
class FeatureSpec:
    key: str
    description: str
    implementable: bool
    note: str
    fn: Callable[[FeatureContext], pd.Series] | None = None


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _pit_values(ctx: FeatureContext, metric: str) -> pd.DataFrame:
    """For each event: current-quarter value (first reported) and q−4 value as known before the event."""
    v = ctx.financial_versions(metric)
    ev = ctx.events[["event_id", "cik", "fiscal_period_end", "available_time_utc"]].copy()
    ev["qn"] = [quarter_number(p) for p in ev["fiscal_period_end"]]
    first = v.sort_values("available_time").drop_duplicates(["cik", "qn"], keep="first")
    cur = ev.merge(first[["cik", "qn", "value"]], on=["cik", "qn"], how="left").rename(columns={"value": "cur"})
    # q−4 as known strictly before the announcement
    prior = v.copy()
    prior["qn"] = prior["qn"] + 4
    m = ev.merge(prior[["cik", "qn", "value", "available_time"]], on=["cik", "qn"], how="left")
    m = m[(m["available_time"] < pd.to_datetime(m["available_time_utc"])) | m["available_time"].isna()]
    m = m.sort_values("available_time").drop_duplicates("event_id", keep="last")
    cur = cur.merge(m[["event_id", "value"]].rename(columns={"value": "yago"}), on="event_id", how="left")
    return cur.set_index("event_id")


def _seasonal_surprise(ctx: FeatureContext, metric: str, sigma_floor_rel: float = 1e-3) -> pd.Series:
    v = ctx.financial_versions(metric)
    ev = ctx.events.sort_values("available_time_utc")
    out = {}
    groups = {k: g.sort_values("available_time") for k, g in v.groupby("cik")}
    first = v.sort_values("available_time").drop_duplicates(["cik", "qn"], keep="first").set_index(["cik", "qn"])["value"]
    for cik, g in ev.groupby("cik"):
        vers = groups.get(cik)
        known: dict[int, float] = {}
        vi = 0
        for r in g.itertuples():
            q = quarter_number(r.fiscal_period_end)
            cur = first.get((cik, q), np.nan)
            if vers is not None:
                t = np.datetime64(pd.Timestamp(r.available_time_utc))
                vt = vers["available_time"].to_numpy()
                while vi < len(vers) and vt[vi] < t:
                    known[int(vers["qn"].iloc[vi])] = float(vers["value"].iloc[vi])
                    vi += 1
            if not np.isfinite(cur):
                out[r.event_id] = np.nan
                continue
            res = compute_sue(pd.Series(known, dtype=float), q, float(cur), 8, 4,
                              max(abs(cur) * sigma_floor_rel, 1.0))
            out[r.event_id] = res.sue_raw
    return pd.Series(out, dtype=float)


def _event_prices(ctx: FeatureContext) -> pd.DataFrame:
    c = ctx.cache()
    if "evprices" in c:
        return c["evprices"]
    ev = ctx.events[["event_id", "ticker", "day0", "d_m1", "d_p1", "timing"]].copy()
    for col in ("day0", "d_m1", "d_p1"):
        ev[col] = pd.to_datetime(ev[col])
    with connect(ctx.db_path, read_only=True) as con:
        con.register("_e", ev)
        df = con.execute("""
            SELECT e.event_id,
                   a.dollar_volume AS dv0, b.dollar_volume AS dv1,
                   (SELECT adv20 FROM price_features p WHERE p.ticker = e.ticker AND p.date < CAST(e.d_m1 AS DATE)
                    ORDER BY p.date DESC LIMIT 1) AS adv_pre,
                   a.open AS o0, a.close AS c0, b.open AS o1, b.close AS c1, m.close AS cm1
            FROM _e e
            LEFT JOIN price_features a ON a.ticker = e.ticker AND a.date = CAST(e.day0 AS DATE)
            LEFT JOIN price_features b ON b.ticker = e.ticker AND b.date = CAST(e.d_p1 AS DATE)
            LEFT JOIN price_features m ON m.ticker = e.ticker AND m.date = CAST(e.d_m1 AS DATE)
        """).df()
        con.unregister("_e")
    df = df.merge(ev[["event_id", "timing"]], on="event_id", how="left").set_index("event_id")
    c["evprices"] = df
    return df


# --------------------------------------------------------------------------
# feature functions
# --------------------------------------------------------------------------
def f_revenue_surprise(ctx):
    return _seasonal_surprise(ctx, "revenue")


def f_gross_margin_change(ctx):
    rev = _pit_values(ctx, "revenue")
    gp = _pit_values(ctx, "gross_profit")
    if gp["cur"].notna().sum() < 10:
        cogs = _pit_values(ctx, "cost_of_revenue")
        gp_cur = rev["cur"] - cogs["cur"]
        gp_ya = rev["yago"] - cogs["yago"]
    else:
        gp_cur, gp_ya = gp["cur"], gp["yago"]
    gm = gp_cur / rev["cur"].where(rev["cur"].abs() > 0)
    gm_ya = gp_ya / rev["yago"].where(rev["yago"].abs() > 0)
    return (gm - gm_ya).clip(-1, 1)


def f_accruals(ctx):
    ni = _pit_values(ctx, "net_income")["cur"]
    ocf = _pit_values(ctx, "operating_cash_flow")["cur"]
    ta = _pit_values(ctx, "total_assets")["cur"]
    return ((ni - ocf) / ta.where(ta > 0)).clip(-1, 1)


def f_ocf_to_earnings(ctx):
    ni = _pit_values(ctx, "net_income")["cur"]
    ocf = _pit_values(ctx, "operating_cash_flow")["cur"]
    return (ocf / ni.abs().where(ni.abs() > 0)).clip(-5, 5)


def f_sue_x_size(ctx):
    e = ctx.events.set_index("event_id")
    return e["sue"] * np.log(e["market_cap"].where(e["market_cap"] > 0) / 1e9)


def f_sue_x_prior_vol(ctx):
    e = ctx.events.set_index("event_id")
    return e["sue"] * e["vol60"]


def _sue_history(ctx) -> pd.DataFrame:
    e = ctx.events[["event_id", "cik", "available_time_utc", "sue_raw"]].sort_values(["cik", "available_time_utc"])
    return e


def f_consecutive_positive_sue(ctx):
    e = _sue_history(ctx)
    out = {}
    for _, g in e.groupby("cik"):
        streak = 0
        for r in g.itertuples():
            if pd.notna(r.sue_raw) and r.sue_raw > 0:
                streak += 1
            else:
                streak = 0
            out[r.event_id] = float(streak) if pd.notna(r.sue_raw) else np.nan
    return pd.Series(out, dtype=float)


def f_sue_momentum(ctx):
    e = _sue_history(ctx)
    e["prev"] = e.groupby("cik")["sue_raw"].shift(1)
    return (e["sue_raw"] - e["prev"]).set_axis(e["event_id"])


def f_volume_spike(ctx):
    p = _event_prices(ctx)
    return ((p["dv0"] + p["dv1"]) / 2 / p["adv_pre"].where(p["adv_pre"] > 0)).clip(0, 50)


def f_reaction_intraday_drift(ctx):
    p = _event_prices(ctx)
    amc = p["timing"].isin(["AMC", "NON_SESSION"])
    o = np.where(amc, p["o1"], p["o0"])
    c = np.where(amc, p["c1"], p["c0"])
    return pd.Series(c / o - 1, index=p.index).clip(-0.5, 0.5)


def _vendor(ctx) -> pd.DataFrame:
    e = ctx.events.set_index("event_id")
    for c in ("fmp_eps_actual", "fmp_eps_estimated", "fmp_revenue_actual", "fmp_revenue_estimated"):
        if c not in e:
            e[c] = np.nan
    return e


def f_analyst_eps_surprise(ctx):
    """(vendor EPS actual − consensus estimate) / price at the decision close."""
    e = _vendor(ctx)
    return ((e["fmp_eps_actual"] - e["fmp_eps_estimated"]) / e["price"].where(e["price"] > 0)).clip(-1, 1)


def f_analyst_revenue_surprise(ctx):
    e = _vendor(ctx)
    est = e["fmp_revenue_estimated"].where(e["fmp_revenue_estimated"].abs() > 0)
    return ((e["fmp_revenue_actual"] - est) / est.abs()).clip(-1, 1)


def f_street_vs_gaap_gap(ctx):
    """Vendor ('street', often adjusted) EPS minus SEC GAAP EPS, scaled by price."""
    e = _vendor(ctx)
    return ((e["fmp_eps_actual"] - e["eps"]) / e["price"].where(e["price"] > 0)).clip(-1, 1)


def _text_col(col):
    def fn(ctx):
        with connect(ctx.db_path, read_only=True) as con:
            df = con.execute(f"SELECT event_id, {col} FROM press_release_text").df()
        return df.set_index("event_id")[col].astype(float)
    return fn


FEATURES: dict[str, FeatureSpec] = {
    "revenue_surprise": FeatureSpec("revenue_surprise", "Standardised unexpected revenue", True,
                                    "Computed from XBRL revenue versions (PIT).", f_revenue_surprise),
    "gross_margin_change": FeatureSpec("gross_margin_change", "YoY gross margin change", True,
                                       "Requires GrossProfit or CostOfRevenue tags; coverage varies by filer.",
                                       f_gross_margin_change),
    "accruals": FeatureSpec("accruals", "(NI − OCF)/Assets", True,
                            "OCF is year-to-date in 10-Qs and is differenced to quarters.", f_accruals),
    "ocf_to_earnings": FeatureSpec("ocf_to_earnings", "OCF / |NI|", True, "Clipped to ±5.", f_ocf_to_earnings),
    "sue_x_size": FeatureSpec("sue_x_size", "SUE × ln(mcap/$1B)", True, "Uses point-in-time market cap.", f_sue_x_size),
    "sue_x_prior_vol": FeatureSpec("sue_x_prior_vol", "SUE × 60d vol", True, "", f_sue_x_prior_vol),
    "consecutive_positive_sue": FeatureSpec("consecutive_positive_sue", "Positive-SUE streak", True,
                                            "Streak resets on a non-positive or missing SUE.", f_consecutive_positive_sue),
    "sue_momentum": FeatureSpec("sue_momentum", "SUE_q − SUE_{q−1}", True, "", f_sue_momentum),
    "volume_spike": FeatureSpec("volume_spike", "Announcement abnormal dollar volume", True,
                                "Uses day0 and day0+1 volume – both inside the EAR window, so PIT-safe for composite "
                                "entries (observable at the close of day0+1).", f_volume_spike),
    "reaction_intraday_drift": FeatureSpec("reaction_intraday_drift", "Close/Open − 1 on reaction day", True,
                                           "Reaction day = day0 (BMO/DURING) or day0+1 (AMC).", f_reaction_intraday_drift),
    "press_release_tone": FeatureSpec("press_release_tone", "Lexicon tone of Exhibit 99.1", True,
                                      "Only for events whose press release text was downloaded (Settings → fetch "
                                      "press releases). Small hand-built lexicon – approximate.", _text_col("tone")),
    "guidance_score": FeatureSpec("guidance_score", "Guidance raised/lowered", True,
                                  "Regex-based; approximate; requires downloaded press releases.",
                                  _text_col("guidance_score")),
    "uncertainty_language": FeatureSpec("uncertainty_language", "Uncertainty word share", True,
                                        "Requires downloaded press releases.", _text_col("uncertainty")),
    "analyst_eps_surprise": FeatureSpec("analyst_eps_surprise", "EPS surprise vs consensus (FMP)", True,
                                        "Requires FMP data (FMP_API_KEY). Consensus is vendor-reported; history fetched "
                                        "after the fact cannot be verified point-in-time – forward snapshots can.",
                                        f_analyst_eps_surprise),
    "analyst_revenue_surprise": FeatureSpec("analyst_revenue_surprise", "Revenue surprise vs consensus (FMP)", True,
                                            "Requires FMP data. Same point-in-time caveat as the EPS consensus.",
                                            f_analyst_revenue_surprise),
    "street_vs_gaap_gap": FeatureSpec("street_vs_gaap_gap", "Vendor EPS − GAAP EPS", True,
                                      "Requires FMP data. Measures adjusted-vs-GAAP earnings gaps.", f_street_vs_gaap_gap),
    "sue_x_institutional": FeatureSpec("sue_x_institutional", "SUE × institutional ownership", False,
                                       "NOT IMPLEMENTABLE: no free point-in-time institutional ownership data is "
                                       "collected (13F parsing is a future module). Not fabricated.", None),
    "short_interest_change": FeatureSpec("short_interest_change", "Short-interest change", False,
                                         "NOT IMPLEMENTABLE: historical short interest is not freely available. "
                                         "Not fabricated.", None),
}


def compute_feature(ctx: FeatureContext, key: str) -> pd.Series:
    spec = FEATURES.get(key)
    if spec is None or not spec.implementable or spec.fn is None:
        raise ValueError(f"Feature '{key}' is not implementable: {spec.note if spec else 'unknown feature'}")
    s = spec.fn(ctx)
    s.name = key
    return s.replace([np.inf, -np.inf], np.nan)
