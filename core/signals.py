"""PEAD signal engine: SUE, EAR, rolling standardisation, composite ranking.

This module is the single source of truth for signals. The backtester, the
paper-trading engine, the Market & Earnings page and the AI research layer
all call ``build_signals`` – there is no second implementation.

Pipeline (per earnings event)
-----------------------------
1. Timeline (core.calendar.signal_timeline): timing class, day0, the session
   after whose close the signal is observable, and the earliest entry session.
2. SUE (core.earnings.compute_sue) from the EPS history *as known strictly
   before the announcement* (sweep-line over XBRL versions by availability).
3. EAR = Σ_{d=−1..+1} (r_i,d − r_IWM,d) around day0 (total returns).
4. Decision-date features (as of the observable close): split-unadjusted
   price, ADV20, 60-day volatility, Corwin–Schultz spread, point-in-time
   market cap → universe flags.
5. Standardisation: for every observable date D, the window is all
   *qualifying* announcements observable in (D − W days, D]. SUE and EAR are
   winsorised at the window's 1st/99th percentiles and z-scored with the
   window mean/stdev. Composite = w_SUE·z(SUE) + w_EAR·z(EAR). The percentile
   rank is computed against the composites in the same trailing window.
   Nothing from after D is used.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import StrategyConfig
from core.calendar import TradingCalendar, session_close_utc, signal_timeline
from core.database import connect, upsert_df
from core.earnings import compute_sue, quarter_number
from core.logging_utils import get_logger
from core.universe import attach_pit_market_cap, universe_flags
from core.vendor_data import (apply_vendor_dates, calendar_projection, load_vendor, match_vendor_earnings,
                              mcap_fallback)

log = get_logger(__name__)

BASE_KEYS = ["signal_mode", "min_eps_observations", "sue_lookback_quarters", "sue_sigma_floor", "ear_benchmark",
             "universe_mode", "bmo_same_day_entry", "sector_source", "exclude_fmp_flagged_types",
             "use_fmp_calendar", "mcap_fallback_fmp", "use_fmp_announcement_dates"]


def base_hash(cfg: StrategyConfig) -> str:
    d = {k: getattr(cfg, k) for k in BASE_KEYS}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------
# Loading helpers
# --------------------------------------------------------------------------
def load_calendar(db_path: Path, benchmark: str = "IWM", extend_days: int = 200) -> TradingCalendar:
    with connect(db_path, read_only=True) as con:
        d = con.execute("SELECT DISTINCT date FROM benchmark_prices WHERE ticker = ? ORDER BY date", [benchmark]).df()
        if d.empty:
            d = con.execute("SELECT DISTINCT date FROM daily_prices ORDER BY date").df()
    if d.empty:
        raise RuntimeError("No price history available to build a trading calendar. Collect data or build the demo.")
    last = pd.Timestamp(d["date"].max()).date()
    return TradingCalendar(d["date"], extend_to=last + pd.Timedelta(days=extend_days))


def _benchmark_returns(con, benchmark: str) -> pd.DataFrame:
    b = con.execute("SELECT date, adj_close FROM benchmark_prices WHERE ticker = ? ORDER BY date", [benchmark]).df()
    if b.empty:
        return pd.DataFrame(columns=["date", "bret"])
    b["bret"] = b["adj_close"].pct_change()
    b["date"] = pd.to_datetime(b["date"])
    return b[["date", "bret"]]


# --------------------------------------------------------------------------
# Stage 1: event base table (expensive, independent of weights/percentile)
# --------------------------------------------------------------------------
def compute_event_base(db_path: Path, cfg: StrategyConfig, cal: TradingCalendar | None = None,
                       as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    cal = cal or load_calendar(db_path, cfg.ear_benchmark)
    with connect(db_path, read_only=True) as con:
        ev = con.execute("""
            SELECT e.*, c.sector AS sic_sector, c.is_adr, c.is_spac, c.is_fund, c.files_10q,
                   c.exclusion_reason AS type_exclusion, c.fmp_sector, c.fmp_is_etf, c.fmp_is_adr, c.fmp_is_fund
            FROM earnings_events e LEFT JOIN companies c USING (cik)
            WHERE e.ticker IS NOT NULL AND e.eps IS NOT NULL
        """).df()
        if ev.empty:
            return pd.DataFrame()
        ev["available_time_utc"] = pd.to_datetime(ev["available_time_utc"])
        if as_of is not None:
            ev = ev[ev["available_time_utc"] <= pd.Timestamp(as_of)]
        eps_v = con.execute("""
            SELECT q.cik, q.metric, q.period_end, q.value, q.available_time
            FROM quarterly_financials q WHERE q.metric IN ('eps_diluted', 'eps_basic')
        """).df()
        bret = _benchmark_returns(con, cfg.ear_benchmark)
        shares = con.execute("SELECT * FROM shares_outstanding").df()
        vendor = load_vendor(con)

    # ---- vendor (FMP) earnings match: cross-check + optional earlier date --
    ev = match_vendor_earnings(ev, vendor["earnings"])
    if cfg.use_fmp_announcement_dates:
        ev = apply_vendor_dates(ev)

    # ---- SUE (sweep line per company) ---------------------------------
    sue_rows = []
    eps_v["available_time"] = pd.to_datetime(eps_v["available_time"])
    eps_v["qn"] = [quarter_number(p) for p in eps_v["period_end"]]
    groups = {k: g.sort_values("available_time") for k, g in eps_v.groupby(["cik", "metric"])}
    for (cik, metric), evg in ev.groupby(["cik", "eps_tag"]):
        vers = groups.get((cik, metric))
        evg = evg.sort_values("available_time_utc")
        known: dict[int, float] = {}
        vi = 0
        if vers is not None:
            v_t = vers["available_time"].to_numpy()
            v_q = vers["qn"].to_numpy()
            v_v = vers["value"].to_numpy(dtype=float)
        for r in evg.itertuples():
            t = np.datetime64(r.available_time_utc)
            if vers is not None:
                while vi < len(v_t) and v_t[vi] < t:
                    known[int(v_q[vi])] = float(v_v[vi])
                    vi += 1
            q = quarter_number(r.fiscal_period_end)
            hist = pd.Series(known, dtype=float)
            res = compute_sue(hist, q, float(r.eps), window=cfg.sue_lookback_quarters,
                              min_obs=cfg.min_eps_observations, sigma_floor=cfg.sue_sigma_floor)
            sue_rows.append({"event_id": r.event_id, "sue_raw": res.sue_raw, "expected_eps": res.expected_eps,
                             "eps_yago": res.eps_yago, "sue_sigma": res.sigma, "sue_n": res.n_obs,
                             "sue_flag": res.flag})
    sue = pd.DataFrame(sue_rows)
    ev = ev.drop(columns=["eps_yago"], errors="ignore").merge(sue, on="event_id", how="left")

    # ---- timeline ---------------------------------------------------------
    tl = [signal_timeline(t, cal, cfg.signal_mode, cfg.bmo_same_day_entry) for t in ev["available_time_utc"]]
    tl = pd.DataFrame(tl, index=ev.index)
    ev["timing"] = tl["timing"]
    ev["day0"] = pd.to_datetime(tl["day0"])
    ev["observable_date"] = pd.to_datetime(tl["observable_date"])
    ev["entry_date"] = pd.to_datetime(tl["entry_date"])
    if "preopen_entry" in tl:
        ev["preopen_entry"] = tl["preopen_entry"].fillna(False).astype(bool)
    i0 = [cal.index_on_or_after(d) if pd.notna(d) else None for d in ev["day0"]]
    ev["d_m1"] = [cal.session(i - 1) if i is not None else None for i in i0]
    ev["d_p1"] = [cal.session(i + 1) if i is not None else None for i in i0]
    last_hist = cal.sessions[cal.n_historical - 1]

    # ---- EAR + decision features (DuckDB joins) ---------------------------
    need = ev[["event_id", "ticker", "d_m1", "day0", "d_p1", "observable_date"]].copy()
    for c in ("d_m1", "day0", "d_p1", "observable_date"):
        need[c] = pd.to_datetime(need[c])
    with connect(db_path, read_only=True) as con:
        con.register("need", need)
        rets = con.execute("""
            SELECT n.event_id, a.ret AS r_m1, b.ret AS r_0, c.ret AS r_p1
            FROM need n
            LEFT JOIN price_features a ON a.ticker = n.ticker AND a.date = CAST(n.d_m1 AS DATE)
            LEFT JOIN price_features b ON b.ticker = n.ticker AND b.date = CAST(n.day0 AS DATE)
            LEFT JOIN price_features c ON c.ticker = n.ticker AND c.date = CAST(n.d_p1 AS DATE)
        """).df()
        feats = con.execute("""
            SELECT n.event_id, p.date AS feat_date, p.raw_close, p.close, p.adv20, p.vol60, p.cs_spread20,
                   p.split_cum_log
            FROM need n ASOF LEFT JOIN price_features p
              ON p.ticker = n.ticker AND p.date <= CAST(n.observable_date AS DATE)
        """).df()
        splits = con.execute("SELECT ticker, date, value FROM corporate_actions WHERE action = 'split'").df()
        con.unregister("need")
    ev = ev.merge(rets, on="event_id", how="left")
    b = bret.set_index("date")["bret"]
    ev["b_m1"] = ev["d_m1"].map(lambda d: b.get(pd.Timestamp(d), np.nan) if pd.notna(d) else np.nan)
    ev["b_0"] = ev["day0"].map(lambda d: b.get(pd.Timestamp(d), np.nan) if pd.notna(d) else np.nan)
    ev["b_p1"] = ev["d_p1"].map(lambda d: b.get(pd.Timestamp(d), np.nan) if pd.notna(d) else np.nan)
    ev["ear"] = (ev["r_m1"] - ev["b_m1"]) + (ev["r_0"] - ev["b_0"]) + (ev["r_p1"] - ev["b_p1"])
    # EAR is not observable until the close of day0+1 has happened
    ev.loc[pd.to_datetime(ev["d_p1"]) > last_hist, "ear"] = np.nan

    feats["feat_date"] = pd.to_datetime(feats["feat_date"])
    ev = ev.merge(feats, on="event_id", how="left")
    stale = (ev["observable_date"] - ev["feat_date"]).dt.days > 7
    for c in ("raw_close", "adv20", "vol60", "cs_spread20"):
        ev.loc[stale, c] = np.nan

    # ---- point-in-time market cap ------------------------------------------
    ev["decision_date"] = ev["observable_date"]
    mc = attach_pit_market_cap(ev[["event_id", "cik", "ticker", "decision_date"]].dropna(subset=["decision_date"]),
                               shares, ev[["event_id", "raw_close"]], splits, cfg.universe_mode)
    ev = ev.merge(mc[["event_id", "market_cap", "mcap_source", "shares_adj"]], on="event_id", how="left")
    ev["price"] = ev["raw_close"]
    if cfg.universe_mode == "approximate" and cfg.mcap_fallback_fmp:
        ev = mcap_fallback(ev, vendor["mcap"])
    ev["type_ok"] = (~ev["is_adr"].fillna(False).astype(bool)) & (~ev["is_spac"].fillna(False).astype(bool)) \
        & (~ev["is_fund"].fillna(False).astype(bool)) & ev["files_10q"].fillna(True).astype(bool)
    if cfg.exclude_fmp_flagged_types:
        ev["type_ok"] &= ~(ev["fmp_is_etf"].fillna(False).astype(bool) | ev["fmp_is_adr"].fillna(False).astype(bool)
                           | ev["fmp_is_fund"].fillna(False).astype(bool))

    # ---- projected next announcement ---------------------------------------
    # own history (PIT), then forward-calendar snapshots taken before the decision close
    ev = _project_next_earnings(ev, cal)
    if cfg.use_fmp_calendar:
        ev = calendar_projection(ev, vendor["calendar"], session_close_utc)
    else:
        ev["projected_source"] = "own_history"

    # ---- sector -------------------------------------------------------------
    if cfg.sector_source == "fmp":
        ev["sector"], ev["sector_source_used"] = ev["fmp_sector"], "fmp"
    elif cfg.sector_source == "sec_sic":
        ev["sector"], ev["sector_source_used"] = ev["sic_sector"], "sec_sic"
    else:
        has = ev["fmp_sector"].notna()
        ev["sector"] = ev["fmp_sector"].where(has, ev["sic_sector"])
        ev["sector_source_used"] = np.where(has, "fmp", "sec_sic")
    ev["sector"] = ev["sector"].fillna("Unknown")
    return ev.reset_index(drop=True)


def _project_next_earnings(ev: pd.DataFrame, cal: TradingCalendar) -> pd.DataFrame:
    """Expected date of the *next* announcement, using only past announcements.

    Primary: the announcement for the quarter one year before the next quarter
    (i.e. quarter q−3), shifted by 364 days (same weekday). Fallback:
    day0 + 91 days. Never uses the actual future announcement.
    """
    ev = ev.copy()
    ev["qn"] = [quarter_number(p) for p in ev["fiscal_period_end"]]
    lookup = ev.set_index(["cik", "qn"])["available_time_utc"]
    lookup = lookup[~lookup.index.duplicated()]
    proj = []
    for r in ev.itertuples():
        prev = lookup.get((r.cik, r.qn - 3))
        if prev is not None and pd.notna(prev) and prev < r.available_time_utc:
            p = pd.Timestamp(prev).normalize() + pd.Timedelta(days=364)
        else:
            p = (pd.Timestamp(r.day0) if pd.notna(r.day0) else pd.Timestamp(r.available_time_utc).normalize()) \
                + pd.Timedelta(days=91)
        proj.append(p)
    ev["projected_next_earnings"] = pd.to_datetime(proj)
    return ev


# --------------------------------------------------------------------------
# Stage 2: universe + rolling standardisation (cheap)
# --------------------------------------------------------------------------
def _window_stats(values: np.ndarray, lo_q: float, hi_q: float) -> tuple[float, float, float, float]:
    v = values[np.isfinite(values)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan, np.nan
    lo, hi = np.quantile(v, lo_q), np.quantile(v, hi_q)
    c = np.clip(v, lo, hi)
    sd = c.std(ddof=1) if len(c) > 1 else np.nan
    return lo, hi, c.mean(), sd


def standardize(base: pd.DataFrame, cfg: StrategyConfig, extra: dict[str, float] | None = None) -> pd.DataFrame:
    """Rolling-window winsorise/z-score/composite/rank.

    ``extra`` maps additional signal columns (e.g. a validated research
    feature) to composite weights. Each extra is z-scored in the same trailing
    window; a missing value contributes 0 (neutral) so the universe is not
    shrunk. This is the hook for multi-signal / IC-weighted composites.
    """
    extra = extra or {}
    if base is None or base.empty:
        return pd.DataFrame()
    df = universe_flags(base, cfg)
    mode = cfg.signal_mode
    need_sue = mode in ("composite", "sue_only")
    need_ear = mode in ("composite", "ear_only")
    valid = df["in_universe"] & df["observable_date"].notna()
    if need_sue:
        valid &= df["sue_raw"].notna()
    if need_ear:
        valid &= df["ear"].notna()
    df["qualifies"] = valid
    for c in ("sue", "z_sue", "z_ear", "composite", "rank_pct"):
        df[c] = np.nan
    df["window_n"] = 0
    q = df[valid].sort_values("observable_date")
    if q.empty:
        df["selected"] = False
        return df
    dates = q["observable_date"].to_numpy()
    sue_v = q["sue_raw"].to_numpy(dtype=float)
    ear_v = q["ear"].to_numpy(dtype=float)
    idx = q.index.to_numpy()
    comp_all = np.full(len(q), np.nan)
    W = np.timedelta64(int(cfg.standardization_window_days), "D")
    ws = cfg.sue_weight if mode == "composite" else (1.0 if mode == "sue_only" else 0.0)
    we = cfg.ear_weight if mode == "composite" else (1.0 if mode == "ear_only" else 0.0)
    out_sue = np.full(len(q), np.nan)
    out_zs = np.full(len(q), np.nan)
    out_ze = np.full(len(q), np.nan)
    out_rank = np.full(len(q), np.nan)
    out_n = np.zeros(len(q), dtype=int)
    out_refvol = np.full(len(q), np.nan)
    vol_v = q["vol60"].to_numpy(dtype=float)
    ex_v = {c: q[c].to_numpy(dtype=float) for c in extra}
    out_zx = {c: np.full(len(q), np.nan) for c in extra}
    uniq = np.unique(dates)
    for D in uniq:
        hi_i = np.searchsorted(dates, D, side="right")
        lo_i = np.searchsorted(dates, D - W, side="right")
        today = np.arange(np.searchsorted(dates, D, side="left"), hi_i)
        n = hi_i - lo_i
        out_n[today] = n
        wv = vol_v[lo_i:hi_i]
        wv = wv[np.isfinite(wv)]
        if len(wv):
            out_refvol[today] = np.median(wv)  # σ_ref for inverse-vol sizing (point-in-time)
        # winsorised SUE is reported even when the window is too thin to z-score
        lo_s, hi_s, mu_s, sd_s = _window_stats(sue_v[lo_i:hi_i], cfg.winsor_lower, cfg.winsor_upper)
        out_sue[today] = np.clip(sue_v[today], lo_s, hi_s) if np.isfinite(lo_s) else sue_v[today]
        if n < cfg.min_window_obs:
            continue
        lo_e, hi_e, mu_e, sd_e = _window_stats(ear_v[lo_i:hi_i], cfg.winsor_lower, cfg.winsor_upper)
        zs = (np.clip(sue_v[today], lo_s, hi_s) - mu_s) / sd_s if sd_s and np.isfinite(sd_s) and sd_s > 0 else np.full(len(today), np.nan)
        ze = (np.clip(ear_v[today], lo_e, hi_e) - mu_e) / sd_e if sd_e and np.isfinite(sd_e) and sd_e > 0 else np.full(len(today), np.nan)
        out_zs[today], out_ze[today] = zs, ze
        zx_sum = np.zeros(len(today))
        for c, wx in extra.items():
            lo_x, hi_x, mu_x, sd_x = _window_stats(ex_v[c][lo_i:hi_i], cfg.winsor_lower, cfg.winsor_upper)
            if sd_x and np.isfinite(sd_x) and sd_x > 0:
                zx = (np.clip(ex_v[c][today], lo_x, hi_x) - mu_x) / sd_x
            else:
                zx = np.full(len(today), np.nan)
            out_zx[c][today] = zx
            zx_sum += wx * np.nan_to_num(zx, nan=0.0)
        if mode == "composite":
            comp = ws * zs + we * ze + zx_sum
        elif mode == "sue_only":
            comp = zs + zx_sum
        else:
            comp = ze + zx_sum
        comp_all[today] = comp
        window_comp = comp_all[lo_i:hi_i]
        window_comp = window_comp[np.isfinite(window_comp)]
        if len(window_comp):
            out_rank[today] = [np.mean(window_comp <= c) if np.isfinite(c) else np.nan for c in comp]
    df.loc[idx, "sue"] = out_sue
    df.loc[idx, "z_sue"] = out_zs
    df.loc[idx, "z_ear"] = out_ze
    df.loc[idx, "composite"] = comp_all
    df.loc[idx, "rank_pct"] = out_rank
    df.loc[idx, "window_n"] = out_n
    for c in extra:
        df[f"z_{c}"] = np.nan
        df.loc[idx, f"z_{c}"] = out_zx[c]
    df["ref_vol"] = np.nan
    df.loc[idx, "ref_vol"] = out_refvol
    df["selected"] = df["qualifies"] & (df["rank_pct"] >= cfg.entry_percentile) & df["entry_date"].notna()
    return df


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
_BASE_CACHE: dict[tuple, pd.DataFrame] = {}


def data_version(db_path: Path) -> str:
    """Changes whenever the underlying event/price data is rebuilt."""
    with connect(db_path, read_only=True) as con:
        r = con.execute("SELECT value FROM db_metadata WHERE key = 'data_version'").fetchone()
    return r[0] if r else "0"


def build_signals(db_path: Path, cfg: StrategyConfig, cal: TradingCalendar | None = None,
                  persist: bool = False, use_cache: bool = True) -> pd.DataFrame:
    key = (str(db_path), base_hash(cfg), data_version(db_path))
    base = _BASE_CACHE.get(key) if use_cache else None
    if base is None:
        base = compute_event_base(db_path, cfg, cal)
        if use_cache:
            _BASE_CACHE.clear()
            _BASE_CACHE[key] = base
    sig = standardize(base, cfg)
    if persist and not sig.empty:
        persist_signals(db_path, sig, cfg)
    return sig


def persist_signals(db_path: Path, sig: pd.DataFrame, cfg: StrategyConfig) -> int:
    out = sig.copy()
    out["signal_hash"] = cfg.signal_hash()
    out["computed_at"] = datetime.now(timezone.utc).replace(tzinfo=None)
    for c in ("day0", "observable_date", "entry_date", "projected_next_earnings"):
        out[c] = pd.to_datetime(out[c]).dt.date
    with connect(db_path) as con:
        con.execute("DELETE FROM calculated_signals WHERE signal_hash = ?", [cfg.signal_hash()])
        return upsert_df(con, "calculated_signals", out, ["signal_hash", "event_id"])
