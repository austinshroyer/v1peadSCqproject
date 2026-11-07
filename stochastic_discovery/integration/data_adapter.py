"""Build a discovery ``Dataset`` from the PEAD database (point-in-time).

Reuses the existing pipeline rather than re-implementing it:

* events, SUE, EAR, composite, universe flags and decision dates come from
  ``core.signals.build_signals`` (the exact objects the backtester trades);
* forward labels come from ``ai_research.validation.forward_labels`` (entry at
  the next open after the decision close, exit at the close ``h`` sessions
  later, minus IWM over the same window);
* round-trip costs come from ``backtesting.costs.estimate_cost``.

Price-window variables are computed in DuckDB with trailing windows and
attached with an ASOF join (latest session ≤ decision date, ≤ 7 days stale),
so a value can never come from after the decision close. The built dataset is
cached on disk, keyed by the database's data version and the strategy config.
"""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from ai_research.validation import HOLDOUT_YEARS, forward_labels
from backtesting.costs import estimate_cost
from config.settings import StrategyConfig
from core.database import connect
from core.logging_utils import get_logger
from core.signals import build_signals, data_version, load_calendar
from stochastic_discovery.expressions.context import CrossSection, EvalContext, build_prev_idx
from stochastic_discovery.expressions.operators import REGISTRY
from stochastic_discovery.integration.dataset import HORIZONS, Dataset, day_number, month_residuals
from stochastic_discovery.integration.variable_registry import SPEC_BY_NAME, coverage_table

log = get_logger(__name__)
DATASET_VERSION = "sade-ds-1"
MIN_COVERAGE = 0.20

DAILY_SQL = r"""
SELECT ticker, date,
  adj_close / NULLIF(LAG(adj_close, 1) OVER t, 0) - 1 AS ret_1d,
  adj_close / NULLIF(LAG(adj_close, 5) OVER t, 0) - 1 AS ret_5d,
  adj_close / NULLIF(LAG(adj_close, 10) OVER t, 0) - 1 AS ret_10d,
  adj_close / NULLIF(LAG(adj_close, 20) OVER t, 0) - 1 AS ret_20d,
  adj_close / NULLIF(LAG(adj_close, 60) OVER t, 0) - 1 AS ret_60d,
  adj_close / NULLIF(LAG(adj_close, 120) OVER t, 0) - 1 AS ret_120d,
  adj_close / NULLIF(LAG(adj_close, 250) OVER t, 0) - 1 AS ret_250d,
  LAG(adj_close, 21) OVER t / NULLIF(LAG(adj_close, 250) OVER t, 0) - 1 AS mom_12_1,
  CASE WHEN COUNT(ret) OVER w20 >= 15 THEN STDDEV_SAMP(ret) OVER w20 END AS vol_20d,
  CASE WHEN COUNT(ret) OVER w60 >= 40 THEN STDDEV_SAMP(ret) OVER w60 END AS vol_60d,
  CASE WHEN COUNT(ret) OVER w120 >= 80 THEN STDDEV_SAMP(ret) OVER w120 END AS vol_120d,
  CASE WHEN COUNT(ret) OVER w60 >= 40 THEN SKEWNESS(ret) OVER w60 END AS ret_skew_60d,
  CASE WHEN COUNT(ret) OVER w20 >= 15 THEN MAX(ret) OVER w20 END AS max_ret_20d,
  AVG(dollar_volume) OVER w20 AS adv_20d,
  CASE WHEN COUNT(*) OVER w60 >= 40 THEN AVG(dollar_volume) OVER w60 END AS adv_60d,
  CASE WHEN COUNT(*) OVER w20 >= 20 THEN adj_close / NULLIF(AVG(adj_close) OVER w20, 0) - 1 END AS ma_dist_20d,
  CASE WHEN COUNT(*) OVER w50 >= 50 THEN adj_close / NULLIF(AVG(adj_close) OVER w50, 0) - 1 END AS ma_dist_50d,
  CASE WHEN COUNT(*) OVER w200 >= 200 THEN adj_close / NULLIF(AVG(adj_close) OVER w200, 0) - 1 END AS ma_dist_200d,
  CASE WHEN COUNT(*) OVER w250 >= 200 THEN adj_close / NULLIF(MAX(adj_close) OVER w250, 0) - 1 END AS high_dist_250d,
  AVG(ABS(ret) / NULLIF(dollar_volume, 0)) OVER w20 * 1e6 AS amihud_raw,
  cs_spread20 AS spread_20d,
  CASE WHEN COUNT(cs_spread) OVER w60 >= 20 THEN AVG(cs_spread) OVER w60 END AS spread_60d,
  dollar_volume AS dvol_1d,
  dollar_volume / NULLIF(AVG(dollar_volume) OVER p20, 0) AS rel_dvol_1d,
  raw_close
FROM price_features
WINDOW t AS (PARTITION BY ticker ORDER BY date),
  w20 AS (PARTITION BY ticker ORDER BY date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW),
  w50 AS (PARTITION BY ticker ORDER BY date ROWS BETWEEN 49 PRECEDING AND CURRENT ROW),
  w60 AS (PARTITION BY ticker ORDER BY date ROWS BETWEEN 59 PRECEDING AND CURRENT ROW),
  w120 AS (PARTITION BY ticker ORDER BY date ROWS BETWEEN 119 PRECEDING AND CURRENT ROW),
  w200 AS (PARTITION BY ticker ORDER BY date ROWS BETWEEN 199 PRECEDING AND CURRENT ROW),
  w250 AS (PARTITION BY ticker ORDER BY date ROWS BETWEEN 249 PRECEDING AND CURRENT ROW),
  p20 AS (PARTITION BY ticker ORDER BY date ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING)
"""

BENCH_SQL = r"""
WITH b AS (
  SELECT date, adj_close,
    adj_close / NULLIF(LAG(adj_close, 1) OVER t, 0) - 1 AS r
  FROM benchmark_prices WHERE ticker = ? WINDOW t AS (ORDER BY date)
), c AS (
  SELECT date, adj_close,
    adj_close / NULLIF(LAG(adj_close, 20) OVER t, 0) - 1 AS iwm_ret_20d,
    adj_close / NULLIF(LAG(adj_close, 60) OVER t, 0) - 1 AS iwm_ret_60d,
    CASE WHEN COUNT(r) OVER w20 >= 15 THEN STDDEV_SAMP(r) OVER w20 END AS iwm_vol_20d,
    CASE WHEN COUNT(r) OVER w60 >= 40 THEN STDDEV_SAMP(r) OVER w60 END AS iwm_vol_60d,
    CASE WHEN COUNT(*) OVER w200 >= 200 THEN (adj_close > AVG(adj_close) OVER w200)::DOUBLE END AS mkt_bull
  FROM b WINDOW t AS (ORDER BY date),
    w20 AS (ORDER BY date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW),
    w60 AS (ORDER BY date ROWS BETWEEN 59 PRECEDING AND CURRENT ROW),
    w200 AS (ORDER BY date ROWS BETWEEN 199 PRECEDING AND CURRENT ROW)
)
SELECT *, CASE WHEN COUNT(iwm_vol_20d) OVER p >= 120
               THEN (iwm_vol_20d > MEDIAN(iwm_vol_20d) OVER p)::DOUBLE END AS mkt_hivol
FROM c WINDOW p AS (ORDER BY date ROWS BETWEEN 252 PRECEDING AND 1 PRECEDING)
"""


def _cache_path(db_path: Path, key: str) -> Path:
    p = Path(db_path).parent.parent / "cache" / "sade"
    p.mkdir(parents=True, exist_ok=True)
    return p / f"dataset_{Path(db_path).stem}_{key}.pkl"


def dataset_key(db_path: Path, cfg: StrategyConfig) -> str:
    raw = f"{DATASET_VERSION}|{data_version(db_path)}|{cfg.config_hash()}"
    return hashlib.sha256(raw.encode()).hexdigest()[:14]


def load_dataset(db_path: Path, cfg: StrategyConfig | None = None, use_cache: bool = True,
                 progress=None) -> Dataset:
    cfg = cfg or StrategyConfig()
    key = dataset_key(db_path, cfg)
    cp = _cache_path(db_path, key)
    if use_cache and cp.exists():
        try:
            with open(cp, "rb") as f:  # self-written local cache file
                ds = pickle.load(f)
            ds._rows = {}
            return ds
        except Exception as e:  # stale / incompatible cache → rebuild
            log.info("dataset cache unreadable (%s); rebuilding", e)
    ds = build_dataset(db_path, cfg, progress)
    ds.meta["cache_key"] = key
    with open(cp, "wb") as f:
        pickle.dump(ds, f, protocol=pickle.HIGHEST_PROTOCOL)
    return ds


def _asof_join(con, ev: pd.DataFrame, table_sql: str, params: list, cols: list[str], by_ticker: bool = True,
               max_stale_days: int = 7) -> pd.DataFrame:
    con.register("_ev", ev)
    con.execute(f"CREATE OR REPLACE TEMP TABLE _w AS {table_sql}", params)
    on = "e.ticker = w.ticker AND e.decision_date >= w.date" if by_ticker else "e.decision_date >= w.date"
    sel = ", ".join(f"CASE WHEN w.date >= e.decision_date - INTERVAL {max_stale_days} DAY THEN w.{c} END AS {c}"
                    for c in cols)
    df = con.execute(f"SELECT e.row_id, {sel} FROM _ev e ASOF LEFT JOIN _w w ON {on}").df()
    con.unregister("_ev")
    return df.set_index("row_id").reindex(ev["row_id"])


def build_dataset(db_path: Path, cfg: StrategyConfig, progress=None) -> Dataset:
    def prog(m, f):
        if progress:
            progress(m, f)

    prog("signals", 0.05)
    cal = load_calendar(db_path, cfg.ear_benchmark)
    sig = build_signals(db_path, cfg, cal)
    ev = sig[sig["decision_date"].notna()].copy()
    ev = ev.sort_values(["decision_date", "available_time_utc", "event_id"]).reset_index(drop=True)
    ev["row_id"] = np.arange(len(ev))
    ev["decision_date"] = pd.to_datetime(ev["decision_date"])
    n = len(ev)
    if n < 50:
        raise ValueError("Not enough events with decision dates to build a discovery dataset (need ≥ 50).")

    prog("daily window features", 0.2)
    daily_cols = ["ret_1d", "ret_5d", "ret_10d", "ret_20d", "ret_60d", "ret_120d", "ret_250d", "mom_12_1", "vol_20d",
                  "vol_60d", "vol_120d", "ret_skew_60d", "max_ret_20d", "adv_20d", "adv_60d", "ma_dist_20d",
                  "ma_dist_50d", "ma_dist_200d", "high_dist_250d", "amihud_raw", "spread_20d", "spread_60d", "dvol_1d",
                  "rel_dvol_1d", "raw_close"]
    bench_cols = ["iwm_ret_20d", "iwm_ret_60d", "iwm_vol_20d", "iwm_vol_60d", "mkt_bull", "mkt_hivol"]
    with connect(db_path, read_only=True) as con:
        keys = ev[["row_id", "ticker", "decision_date"]]
        d = _asof_join(con, keys, DAILY_SQL, [], daily_cols)
        b = _asof_join(con, keys, BENCH_SQL, [cfg.ear_benchmark], bench_cols, by_ticker=False)
        # announcement-window prices
        ann = ev[["row_id", "ticker", "day0", "d_m1", "d_p1", "timing"]].copy()
        for c in ("day0", "d_m1", "d_p1"):
            ann[c] = pd.to_datetime(ann[c])
        con.register("_a", ann)
        a = con.execute("""
            SELECT a.row_id, p0.dollar_volume AS dv0, p1.dollar_volume AS dv1,
                   p0.open * p0.adj_factor AS o0_adj, p1.open * p1.adj_factor AS o1_adj,
                   p0.adj_close AS c0_adj, pm.adj_close AS cm1_adj,
                   (SELECT adv20 FROM price_features q WHERE q.ticker = a.ticker AND q.date < CAST(a.d_m1 AS DATE)
                    ORDER BY q.date DESC LIMIT 1) AS adv_pre
            FROM _a a
            LEFT JOIN price_features p0 ON p0.ticker = a.ticker AND p0.date = CAST(a.day0 AS DATE)
            LEFT JOIN price_features p1 ON p1.ticker = a.ticker AND p1.date = CAST(a.d_p1 AS DATE)
            LEFT JOIN price_features pm ON pm.ticker = a.ticker AND pm.date = CAST(a.d_m1 AS DATE)
        """).df().set_index("row_id").reindex(ev["row_id"])
        con.unregister("_a")

    prog("event variables", 0.45)
    f = lambda s: pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)  # noqa: E731
    price = f(ev["price"])
    pos = lambda x: np.where(x > 0, x, np.nan)  # noqa: E731
    V: dict[str, np.ndarray] = {}
    V["sue"] = f(ev["sue_raw"])
    V["eps"] = f(ev["eps"])
    V["eps_yoy"] = f(ev["eps"]) - f(ev["eps_yago"])
    V["eps_yoy_scaled"] = np.clip(V["eps_yoy"] / pos(price), -1, 1)
    V["earnings_vol"] = np.clip(f(ev["sue_sigma"]) / pos(price), 0, 1)
    rev = f(ev["revenue"])
    V["revenue_log"] = np.sign(rev) * np.log1p(np.abs(rev))
    # revenue q−4 known before the announcement (same company, quarter number − 4)
    r4 = ev[["cik", "qn", "revenue", "available_time_utc"]].copy()
    r4["qn"] = r4["qn"] + 4
    m = ev[["row_id", "cik", "qn", "available_time_utc"]].merge(r4, on=["cik", "qn"], how="left", suffixes=("", "_p"))
    m = m[m["available_time_utc_p"] < m["available_time_utc"]].drop_duplicates("row_id", keep="last")
    rev_p = m.set_index("row_id")["revenue"].reindex(ev["row_id"]).to_numpy(dtype=float)
    V["revenue_growth"] = np.clip(np.where(np.abs(rev_p) > 0, rev / np.where(np.abs(rev_p) > 0, np.abs(rev_p), 1) - np.sign(rev_p), np.nan), -5, 5)
    V["net_margin"] = np.clip(f(ev["net_income"]) / np.where(np.abs(rev) > 0, np.abs(rev), np.nan), -5, 5)
    V["report_lag_days"] = ((pd.to_datetime(ev["available_time_utc"]) - pd.to_datetime(ev["fiscal_period_end"]))
                            .dt.total_seconds() / 86400).to_numpy(dtype=float)
    V["sue_history_n"] = f(ev["sue_n"])
    timing = ev["timing"].astype(str).to_numpy()
    V["is_amc"] = np.isin(timing, ["AMC", "NON_SESSION"]).astype(float)
    V["is_bmo"] = (timing == "BMO").astype(float)
    if "fmp_eps_actual" in ev:
        V["analyst_eps_surprise"] = np.clip((f(ev["fmp_eps_actual"]) - f(ev["fmp_eps_estimated"])) / pos(price), -1, 1)
        est = f(ev["fmp_revenue_estimated"])
        V["analyst_revenue_surprise"] = np.clip((f(ev["fmp_revenue_actual"]) - est) / np.where(np.abs(est) > 0, np.abs(est), np.nan), -1, 1)
    V["ear"] = f(ev["ear"])
    V["pre_ret"] = f(ev["r_m1"]) - f(ev["b_m1"])
    V["day0_ret"] = f(ev["r_0"]) - f(ev["b_0"])
    V["day1_ret"] = f(ev["r_p1"]) - f(ev["b_p1"])
    amc = np.isin(timing, ["AMC", "NON_SESSION"])
    o_r = np.where(amc, a["o1_adj"].to_numpy(float), a["o0_adj"].to_numpy(float))
    c_prev = np.where(amc, a["c0_adj"].to_numpy(float), a["cm1_adj"].to_numpy(float))
    V["gap"] = np.clip(o_r / pos(c_prev) - 1, -0.9, 3)
    V["rel_volume"] = np.clip((a["dv0"].to_numpy(float) + a["dv1"].to_numpy(float)) / 2 / pos(a["adv_pre"].to_numpy(float)), 0, 100)
    for c in ("ret_1d", "ret_5d", "ret_10d", "ret_20d", "ret_60d", "ret_120d", "ret_250d", "mom_12_1", "ma_dist_20d",
              "ma_dist_50d", "ma_dist_200d", "high_dist_250d", "max_ret_20d", "ret_skew_60d", "rel_dvol_1d", "vol_20d",
              "vol_60d", "vol_120d", "spread_20d"):
        V[c] = d[c].to_numpy(dtype=float)
    for c in bench_cols:
        V[c] = b[c].to_numpy(dtype=float)
    V["rel_strength_60d"] = V["ret_60d"] - V["iwm_ret_60d"]
    V["dvol_log_1d"] = np.log1p(np.maximum(d["dvol_1d"].to_numpy(float), 0))
    V["volume_change"] = np.clip(d["adv_20d"].to_numpy(float) / pos(d["adv_60d"].to_numpy(float)), 0, 20)
    V["vol_change"] = np.clip(V["vol_20d"] / pos(V["vol_60d"]), 0, 20)
    V["vol_rel_mkt"] = np.clip(V["vol_60d"] / pos(V["iwm_vol_60d"]), 0, 50)
    V["adv_log_20d"] = np.log1p(np.maximum(d["adv_20d"].to_numpy(float), 0))
    mcap = f(ev["market_cap"])
    V["turnover_20d"] = np.clip(d["adv_20d"].to_numpy(float) / pos(mcap), 0, 1)
    V["spread_change"] = np.clip(V["spread_20d"] / pos(d["spread_60d"].to_numpy(float)), 0, 20)
    V["amihud_20d"] = np.log1p(np.maximum(d["amihud_raw"].to_numpy(float), 0))
    V["log_mcap"] = np.log(pos(mcap))
    V["log_price"] = np.log(pos(price))
    V = {k: np.where(np.isfinite(v), v, np.nan).astype(float) for k, v in V.items()}

    prog("structure", 0.6)
    dates = day_number(ev["decision_date"])
    order_key = dates * 10_000_000 + np.arange(n)  # decision date, then announcement order
    prev_idx = build_prev_idx(ev["cik"].to_numpy(), order_key)
    in_univ = ev["in_universe"].fillna(False).to_numpy(dtype=bool)
    cs = CrossSection(dates, in_univ, int(cfg.standardization_window_days), 10)
    sec_codes, sec_names = pd.factorize(ev["sector"].fillna("Unknown"))
    ctx0 = EvalContext(n, V, prev_idx, cs, sec_codes.astype(np.int64), np.full(n, -1))
    V["eps_consistency_8q"] = REGISTRY["consistency"].fn(ctx0, [V["eps_yoy"]], {"w": 8})
    size_r = cs.rank(V["log_mcap"])
    size_bucket = np.where(np.isfinite(size_r), np.minimum((np.nan_to_num(size_r) * 3).astype(int), 2), -1)
    ctx = EvalContext(n, V, prev_idx, cs, sec_codes.astype(np.int64), size_bucket.astype(np.int64))

    prog("forward labels", 0.7)
    eval_mask = ev["qualifies"].fillna(False).to_numpy(dtype=bool) & ev["entry_date"].notna().to_numpy()
    q = ev[eval_mask]
    labels, label_end = {}, {}
    for h in HORIZONS:
        lab = forward_labels(db_path, q, cal, h)
        mm = ev[["event_id"]].merge(lab, on="event_id", how="left")
        labels[h] = np.clip(mm["fwd_excess"].to_numpy(dtype=float), -0.95, 5.0)
        le = pd.to_datetime(mm["label_end"])
        label_end[h] = np.where(le.notna(), day_number(le.fillna(pd.Timestamp("2200-01-01"))), 10 ** 9)
        prog(f"forward labels h={h}", 0.7 + 0.04 * HORIZONS.index(h))

    dts = pd.to_datetime(ev["decision_date"])
    month = (dts.dt.year * 12 + dts.dt.month - 1).to_numpy()
    comp = f(ev["composite"])
    resid = {h: month_residuals(labels[h], comp, month, eval_mask) for h in HORIZONS}

    prog("costs", 0.92)
    notional = cfg.initial_capital * cfg.max_position_weight
    cost = np.array([estimate_cost(notional, p if np.isfinite(p) else 10.0, s, v, adv, cfg.impact_k,
                                   cfg.default_spread_bps).total_bps
                     for p, s, v, adv in zip(price, V["spread_20d"], V["vol_60d"], d["adv_20d"].to_numpy(float))])
    cost_rt = 2 * cost / 1e4

    last_dec = dts[eval_mask].max()
    holdout_start = int(day_number([last_dec - pd.DateOffset(years=HOLDOUT_YEARS)])[0])

    # drop variables that are (nearly) absent – never fabricate
    cov = {k: float(np.isfinite(v[eval_mask]).mean()) if eval_mask.any() else 0.0 for k, v in V.items()}
    keep = {k: v for k, v in V.items() if cov[k] >= MIN_COVERAGE and k in SPEC_BY_NAME}
    dropped = sorted(set(V) - set(keep))
    ctx = EvalContext(n, keep, prev_idx, cs, sec_codes.astype(np.int64), size_bucket.astype(np.int64))
    frame = ev[["event_id", "ticker", "cik", "decision_date", "entry_date", "timing", "qualifies"]].copy()
    frame["sector"] = ev["sector"].fillna("Unknown").to_numpy()
    refs = {"SUE": V["sue"], "EAR": V["ear"], "composite": comp, "log_mcap": V["log_mcap"],
            "vol_60d": V["vol_60d"], "ret_60d": V["ret_60d"]}
    ds = Dataset(
        name="pead_db", frame=frame, ctx=ctx,
        var_types={k: SPEC_BY_NAME[k].dtype for k in keep},
        var_category={k: SPEC_BY_NAME[k].category for k in keep},
        labels=labels, label_end=label_end, resid=resid, eval_mask=eval_mask, dates=dates, month=month,
        year=dts.dt.year.to_numpy(), cost_rt=cost_rt, refs=refs,
        regimes={"hivol": V["mkt_hivol"], "bull": V["mkt_bull"]}, holdout_start=holdout_start,
        meta={"data_version": data_version(db_path), "strategy_config_hash": cfg.config_hash(), "n_events": int(n),
              "n_eligible": int(eval_mask.sum()), "holdout_start": str(pd.Timestamp(holdout_start, unit="D").date()),
              "dropped_low_coverage": dropped, "sectors": list(map(str, sec_names)), "db_path": str(db_path),
              "first_date": str(dts.min().date()), "last_date": str(dts.max().date()),
              "dataset_version": DATASET_VERSION},
    )
    ds.coverage = coverage_table(frame, keep, eval_mask, dts)
    ds.meta["dataset_hash"] = ds.fingerprint_hash()
    prog("done", 1.0)
    return ds
