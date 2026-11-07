"""Variable registry: every input the grammar may use, with provenance and PIT rule.

A variable enters a discovery dataset only if it is actually computed from
data in the database. Coverage / missing-rate / date range are measured when a
dataset is built (``VarSpec`` + ``coverage_table``). Variables below a minimum
coverage are excluded automatically, and an individual observation simply has
a missing value when its inputs did not exist at that time.

Availability rule for every variable: value known at the event's DECISION
time – the close of the session on which the composite PEAD signal becomes
observable (day0+1). Price-window variables are computed from sessions dated
≤ decision date (as-of join, max 7 days stale); event variables come from the
point-in-time event table (SUE uses only filings accepted before the
announcement); market variables from IWM sessions ≤ decision date.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

AVAIL_DECISION = "close of decision date (day0+1)"


@dataclass
class VarSpec:
    name: str
    category: str
    description: str
    source: str
    calculation: str
    lookback: str
    dtype: str = "num"
    family: str | None = None
    window: int | None = None
    availability: str = AVAIL_DECISION
    optional: bool = False  # e.g. needs the FMP integration


def _v(*a, **k) -> VarSpec:
    return VarSpec(*a, **k)


SEC, PX, IWM, EV, FMP = "SEC EDGAR XBRL / 8-K", "daily prices (price_features)", "IWM benchmark", "earnings_events + prices", "Financial Modeling Prep"

SPECS: list[VarSpec] = [
    # ---- earnings
    _v("sue", "earnings", "Standardised unexpected earnings (seasonal random walk with drift)", SEC,
       "(EPS_q − EPS_{q−4} − drift) / σ of prior YoY changes; prior quarters as filed before the announcement",
       "8 prior quarters (min 6)"),
    _v("eps", "earnings", "Diluted EPS of the announced quarter (first filed)", SEC, "XBRL EarningsPerShareDiluted", "—"),
    _v("eps_yoy", "earnings", "EPS change vs the same quarter a year earlier", SEC, "EPS_q − EPS_{q−4} (PIT)", "4 quarters"),
    _v("eps_yoy_scaled", "earnings", "EPS YoY change scaled by price", SEC, "(EPS_q − EPS_{q−4}) / price at decision",
       "4 quarters"),
    _v("eps_consistency_8q", "earnings", "Share of the last 8 events with a positive EPS YoY change", SEC,
       "consistency(eps_yoy, 8) over the company's event history", "8 events"),
    _v("earnings_vol", "earnings", "Earnings volatility (σ of YoY EPS changes) / price", SEC, "sue_sigma / price",
       "8 quarters"),
    _v("revenue_log", "earnings", "Signed log of quarterly revenue", SEC, "sign·ln(1+|revenue|)", "—"),
    _v("revenue_growth", "earnings", "Revenue YoY growth", SEC, "rev_q / rev_{q−4} − 1 (q−4 filed before announcement)",
       "4 quarters"),
    _v("net_margin", "earnings", "Net income / revenue", SEC, "net_income_q / revenue_q (clipped ±5)", "—"),
    _v("report_lag_days", "earnings", "Days from fiscal period end to the announcement", SEC,
       "available_time − fiscal_period_end", "—"),
    _v("sue_history_n", "earnings", "Number of prior YoY changes available to SUE", SEC, "count", "8 quarters"),
    _v("is_amc", "earnings", "Announced after the close / outside sessions", "8-K acceptance timestamp",
       "timing ∈ {AMC, NON_SESSION}", "—", dtype="bool"),
    _v("is_bmo", "earnings", "Announced before the open", "8-K acceptance timestamp", "timing = BMO", "—", dtype="bool"),
    _v("analyst_eps_surprise", "earnings", "EPS surprise vs vendor consensus / price", FMP,
       "(vendor EPS − consensus) / price. Vendor-reconstructed history – NOT verifiable point-in-time", "—",
       optional=True),
    _v("analyst_revenue_surprise", "earnings", "Revenue surprise vs vendor consensus", FMP,
       "(vendor revenue − consensus) / |consensus|. Same PIT caveat", "—", optional=True),
    # ---- announcement reaction
    _v("ear", "announcement", "Earnings announcement return (3-day, IWM-adjusted)", EV, "Σ (r − r_IWM) over days −1..+1",
       "3 sessions"),
    _v("pre_ret", "announcement", "Abnormal return on day −1", EV, "r_{−1} − r_IWM,{−1}", "1 session"),
    _v("day0_ret", "announcement", "Abnormal return on day 0", EV, "r_0 − r_IWM,0", "1 session"),
    _v("day1_ret", "announcement", "Abnormal return on day +1", EV, "r_{+1} − r_IWM,{+1}", "1 session"),
    _v("gap", "announcement", "Overnight price gap on the reaction day", EV,
       "open_reaction / close_previous − 1 (reaction = day0 for BMO/DURING, day0+1 otherwise; total-return adjusted)",
       "2 sessions"),
    _v("rel_volume", "announcement", "Announcement abnormal dollar volume", EV,
       "mean(dollar volume day0, day+1) / 20-day ADV before day −1", "22 sessions"),
    # ---- price action
    *[_v(f"ret_{w}d", "price", f"{w}-session total return", PX, f"adj_close_t / adj_close_(t−{w}) − 1", f"{w} sessions",
         family="ret", window=w) for w in (1, 5, 10, 20, 60, 120, 250)],
    _v("mom_12_1", "price", "12-1 month momentum", PX, "adj_close_(t−21) / adj_close_(t−250) − 1", "250 sessions"),
    *[_v(f"ma_dist_{w}d", "price", f"Distance from the {w}-day moving average", PX, f"adj_close / MA{w} − 1",
         f"{w} sessions", family="ma_dist", window=w) for w in (20, 50, 200)],
    _v("high_dist_250d", "price", "Distance from the 52-week high", PX, "adj_close / max(adj_close, 250) − 1",
       "250 sessions"),
    _v("rel_strength_60d", "price", "60-session return relative to IWM", PX + " + " + IWM, "ret_60d − IWM ret_60d",
       "60 sessions"),
    _v("max_ret_20d", "price", "Largest daily return in 20 sessions", PX, "max(ret, 20)", "20 sessions"),
    _v("ret_skew_60d", "price", "Skewness of daily returns", PX, "skewness(ret, 60)", "60 sessions"),
    # ---- volume
    _v("rel_dvol_1d", "volume", "Decision-day dollar volume vs prior 20-day average", PX, "dv_t / mean(dv_{t−20..t−1})",
       "21 sessions"),
    _v("dvol_log_1d", "volume", "Log decision-day dollar volume", PX, "ln(1 + close·volume)", "1 session"),
    _v("volume_change", "volume", "20-day vs 60-day ADV ratio", PX, "ADV20 / ADV60", "60 sessions"),
    # ---- volatility
    *[_v(f"vol_{w}d", "volatility", f"{w}-session daily return volatility", PX, f"stdev(ret, {w})", f"{w} sessions",
         family="vol", window=w) for w in (20, 60, 120)],
    _v("vol_change", "volatility", "Volatility change (20d / 60d)", PX, "vol_20d / vol_60d", "60 sessions"),
    _v("vol_rel_mkt", "volatility", "Volatility relative to the market", PX + " + " + IWM, "vol_60d / IWM vol_60d",
       "60 sessions"),
    # ---- liquidity
    _v("adv_log_20d", "liquidity", "Log 20-day average dollar volume", PX, "ln(1 + ADV20)", "20 sessions"),
    _v("turnover_20d", "liquidity", "Turnover (ADV / market cap)", PX + " + SEC shares", "ADV20 / market cap",
       "20 sessions"),
    _v("spread_20d", "liquidity", "Estimated bid-ask spread (Corwin–Schultz, 20-day mean)", PX, "mean(cs_spread, 20)",
       "20 sessions"),
    _v("spread_change", "liquidity", "Spread change (20d / 60d)", PX, "spread_20d / spread_60d", "60 sessions"),
    _v("amihud_20d", "liquidity", "Amihud illiquidity (log)", PX, "ln(1 + 1e6·mean(|ret| / dollar volume, 20))",
       "20 sessions"),
    # ---- company
    _v("log_mcap", "company", "Log point-in-time market cap", PX + " + SEC shares", "ln(price × PIT shares)", "—"),
    _v("log_price", "company", "Log split-unadjusted price", PX, "ln(raw close)", "—"),
    # ---- market
    *[_v(f"iwm_ret_{w}d", "market", f"IWM {w}-session return", IWM, f"IWM adj_close_t / adj_close_(t−{w}) − 1",
         f"{w} sessions", family="iwm_ret", window=w) for w in (20, 60)],
    *[_v(f"iwm_vol_{w}d", "market", f"IWM {w}-session volatility", IWM, f"stdev(IWM ret, {w})", f"{w} sessions",
         family="iwm_vol", window=w) for w in (20, 60)],
    _v("mkt_hivol", "market", "High-volatility regime", IWM,
       "IWM vol_20d > median of IWM vol_20d over the previous 252 sessions", "272 sessions", dtype="bool"),
    _v("mkt_bull", "market", "Bull regime", IWM, "IWM above its 200-day moving average", "200 sessions", dtype="bool"),
]
SPEC_BY_NAME = {s.name: s for s in SPECS}

# Columns that must NEVER be visible to the grammar (labels and post-decision data)
FORBIDDEN_PREFIXES = ("fwd_", "label", "resid_", "exit_", "pnl")


def families(names: list[str]) -> dict[str, list[str]]:
    fam: dict[str, list[str]] = {}
    for n in names:
        s = SPEC_BY_NAME.get(n)
        if s and s.family:
            fam.setdefault(s.family, []).append(n)
    return {n: fam[SPEC_BY_NAME[n].family] for n in names if SPEC_BY_NAME.get(n) and SPEC_BY_NAME[n].family}


def coverage_table(frame: pd.DataFrame, variables: dict[str, np.ndarray], eval_mask: np.ndarray,
                   dates: pd.Series) -> pd.DataFrame:
    rows = []
    for name, arr in variables.items():
        s = SPEC_BY_NAME.get(name, VarSpec(name, "other", name, "derived", "", ""))
        ok = np.isfinite(arr) & eval_mask
        d = dates[ok]
        rows.append({**{k: v for k, v in asdict(s).items() if k not in ("optional",)},
                     "coverage": float(ok.sum() / max(eval_mask.sum(), 1)),
                     "missing_rate": float(1 - ok.sum() / max(eval_mask.sum(), 1)),
                     "first_date": str(d.min().date()) if len(d) else None,
                     "last_date": str(d.max().date()) if len(d) else None})
    return pd.DataFrame(rows)
