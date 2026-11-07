"""Candidate evaluation: signal → integrity checks → predictive metrics → objectives + fingerprint.

Two phases so duplicates never touch the labels:

1. ``compute_signal`` evaluates the formula (variables only), runs numerical /
   coverage checks and computes an orientation-free *behavioural hash* of the
   signal's within-sample ranks. A candidate whose hash was already scored is a
   duplicate (mathematically or behaviourally equivalent) and is not re-scored
   or counted as a new trial.
2. ``score`` computes metrics on the DISCOVERY period only (never the holdout).

Objectives (all maximised by NSGA-II):

* predictive   – walk-forward OOS rank-IC t-statistic at the candidate's horizon
                 (direction fitted on purged earlier months only), overlap-adjusted
* stability    – ½·share of OOS folds with positive IC + ½·share of years with
                 positive IC (direction = full-period sign)
* simplicity   – −complexity (nodes + ½depth + 2·conditionals + ½·variables)
* independence – 1 − max |rank corr| with SUE, EAR and the PEAD composite
* novelty      – added later by the novelty module (depends on the population)
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from stochastic_discovery.expressions.evaluator import Memo, evaluate
from stochastic_discovery.expressions.expression_tree import Expression
from stochastic_discovery.evaluation.predictive_metrics import (HorizonView, label_ranks, month_rank, monthly_ic,
                                                                overlap_factor, pooled_corr, quintile_profile, t_stat,
                                                                view, walk_forward)
from stochastic_discovery.integration.dataset import Dataset

REF_KEYS = ("SUE", "EAR", "composite", "log_mcap", "vol_60d", "ret_60d")
FP_NAMES = ([f"corr_{k}" for k in REF_KEYS] + [f"ic_h{h}" for h in (5, 10, 20, 40, 60)]
            + ["ic_small", "ic_mid", "ic_large", "ic_hivol", "ic_lovol", "ic_bull", "ic_bear", "sector_dispersion"]
            + [f"q{i}_ret" for i in range(1, 6)] + ["skew", "kurtosis", "mode_share"])
OBJECTIVES = ("predictive", "novelty", "stability", "simplicity", "independence")


@dataclass
class EvalSettings:
    k_folds: int = 4
    min_coverage: float = 0.5
    min_unique: int = 8
    max_mode_share: float = 0.9


@dataclass
class EvalResult:
    valid: bool
    reason: str = ""
    signal_hash: str = ""
    coverage: float = 0.0
    objectives: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    fingerprint: np.ndarray | None = None
    niche: tuple | None = None
    eval_seconds: float = 0.0
    duplicate_of: str | None = None


def _refs_view(ds: Dataset, v: HorizonView) -> dict:
    key = ("refs", v.h, int(v.idx[0]) if len(v.idx) else -1, len(v.idx))
    if key not in ds._rows:
        rr = {k: month_rank(ds.refs[k][v.idx], v.g) for k in REF_KEYS if k in ds.refs}
        y = v.y
        mm = pd.Series(y).groupby(v.g).transform("mean").to_numpy()
        ds._rows[key] = {"ranks": rr, "ydm": y - mm, "ysd": float(np.nanstd(y)) or 1.0}
    return ds._rows[key]


def compute_signal(expr: Expression, ds: Dataset, memo: Memo | None, st: EvalSettings) -> tuple[np.ndarray, EvalResult]:
    t0 = time.perf_counter()
    x = evaluate(expr, ds.ctx, memo)
    rows = ds.discovery_eval_rows()
    xd = x[rows]
    fin = np.isfinite(xd)
    cov = float(fin.mean()) if len(xd) else 0.0
    res = EvalResult(valid=False, coverage=cov)
    if cov < st.min_coverage:
        res.reason = f"coverage {cov:.0%} < {st.min_coverage:.0%}"
    else:
        vals = xd[fin]
        u, c = np.unique(np.round(vals, 10), return_counts=True)
        if len(u) < st.min_unique:
            res.reason = f"near-constant signal ({len(u)} distinct values)"
        elif c.max() / len(vals) > st.max_mode_share:
            res.reason = f"degenerate signal ({c.max() / len(vals):.0%} of observations share one value)"
        elif not np.isfinite(np.std(vals)) or np.std(vals) == 0:
            res.reason = "numerically unstable"
        else:
            res.valid = True
    # orientation-free behavioural hash: integer mid-ranks, mirrored to a canonical orientation, quantised
    r = pd.Series(xd).rank(method="average").to_numpy()
    fin_r = np.isfinite(r)
    n_f = int(fin_r.sum())
    v2 = np.where(fin_r, np.round(2 * np.nan_to_num(r) - 1), -1).astype(np.int64)  # 1 … 2n−1
    if n_f > 1:
        ref = np.random.default_rng(12345).standard_normal(len(xd))
        if np.dot(v2[fin_r] - n_f, ref[fin_r]) < 0:
            v2[fin_r] = 2 * n_f - v2[fin_r]
    q = np.where(fin_r, (v2 * 200) // max(2 * n_f, 1), -1).astype(np.int16)
    h1 = hashlib.sha1(q.tobytes()).hexdigest()
    res.signal_hash = f"{h1[:20]}@{expr.horizon}"
    res.eval_seconds = time.perf_counter() - t0
    return x, res


def _bin(v: float, edges: tuple) -> int:
    if not np.isfinite(v):
        return 1
    return int(np.searchsorted(edges, v))


def score(expr: Expression, x: np.ndarray, ds: Dataset, res: EvalResult, st: EvalSettings) -> EvalResult:
    t0 = time.perf_counter()
    h = expr.horizon
    v = view(ds, h)
    xs = x[v.idx]
    M = len(v.months)
    rx = month_rank(xs, v.g)
    ry, rres = label_ranks(xs, v)
    ic = monthly_ic(rx, ry, v.g, M)
    ov = overlap_factor(h)
    signed, dirm, folds = walk_forward(ic, v.first_day, v.max_end, st.k_folds, ds.embargo_days)
    oos_mean = float(np.nanmean(signed)) if np.isfinite(signed).any() else float("nan")
    oos_t = t_stat(signed, ov)
    ic_is = float(np.nanmean(ic)) if np.isfinite(ic).any() else float("nan")
    d_full = 1.0 if not np.isfinite(ic_is) or ic_is >= 0 else -1.0
    inc = monthly_ic(rx, rres, v.g, M)
    inc_signed = np.where(dirm != 0, dirm * inc, np.nan)
    # OOS quintile economics (direction known before each month)
    drow = dirm[v.g]
    srx = np.where(drow > 0, rx, np.where(drow < 0, 1 - rx, np.nan))
    top = srx > 0.8
    bot = srx <= 0.2
    y, cost = v.y, v.cost
    gross_top = float(np.nanmean(y[top])) if top.any() else float("nan")
    net_top = float(np.nanmean((y - cost)[top])) if top.any() else float("nan")
    ls = gross_top - float(np.nanmean(y[bot])) if bot.any() and top.any() else float("nan")
    # stability
    yr_of_month = (v.months // 12)
    yr_ic = pd.Series(d_full * ic).groupby(yr_of_month).mean().dropna()
    year_pos = float((yr_ic > 0).mean()) if len(yr_ic) else 0.0
    fold_pos = float(np.mean([f["oos_ic"] > 0 for f in folds])) if folds else 0.0
    stability = 0.5 * fold_pos + 0.5 * year_pos
    # behaviour / fingerprint (direction-normalised)
    R = _refs_view(ds, v)
    sx = rx if d_full > 0 else month_rank(-xs, v.g)
    sry = np.where(np.isfinite(xs), ry, np.nan)
    corr = {k: pooled_corr(sx, R["ranks"][k]) for k in REF_KEYS if k in R["ranks"]}
    indep = 1 - max((abs(corr.get(k, 0.0)) if np.isfinite(corr.get(k, np.nan)) else 0.0)
                    for k in ("SUE", "EAR", "composite"))
    hz = {}
    for hh in (5, 10, 20, 40, 60):
        if hh == h:
            hz[hh] = d_full * ic_is if np.isfinite(ic_is) else np.nan
        elif hh in ds.labels:
            vv = view(ds, hh)
            xx = x[vv.idx]
            r2 = month_rank(xx, vv.g)
            ry2, _ = label_ranks(xx, vv)
            i2 = monthly_ic(r2, ry2, vv.g, len(vv.months))
            hz[hh] = d_full * float(np.nanmean(i2)) if np.isfinite(i2).any() else np.nan
        else:
            hz[hh] = np.nan
    sub = {}
    for b, nm in enumerate(("small", "mid", "large")):
        sub[nm] = pooled_corr(sx, sry, v.size == b)
    for k, r in v.regimes.items():
        sub[k + "_1"] = pooled_corr(sx, sry, r == 1)
        sub[k + "_0"] = pooled_corr(sx, sry, r == 0)
    sec_ic = [pooled_corr(sx, sry, v.sector == s, min_n=50) for s in np.unique(v.sector)]
    sec_ic = [c for c in sec_ic if np.isfinite(c)]
    qp = quintile_profile(sx, R["ydm"])
    vals = d_full * xs[np.isfinite(xs)]
    sk = float(stats.skew(vals)) if len(vals) > 3 else 0.0
    ku = float(stats.kurtosis(vals)) if len(vals) > 3 else 0.0
    _, cnts = np.unique(np.round(vals, 10), return_counts=True)
    th = lambda z, s: float(np.tanh(z / s)) if np.isfinite(z) else 0.0  # noqa: E731
    fp = ([th(corr.get(k, np.nan), 1.0) for k in REF_KEYS]
          + [th(hz[hh], 0.05) for hh in (5, 10, 20, 40, 60)]
          + [th(sub["small"], 0.1), th(sub["mid"], 0.1), th(sub["large"], 0.1),
             th(sub.get("hivol_1", np.nan), 0.1), th(sub.get("hivol_0", np.nan), 0.1),
             th(sub.get("bull_1", np.nan), 0.1), th(sub.get("bull_0", np.nan), 0.1),
             th(float(np.std(sec_ic)) if len(sec_ic) > 1 else np.nan, 0.1)]
          + [th(qv / R["ysd"], 0.05) for qv in qp]
          + [th(sk, 3.0), th(np.log1p(max(ku, -0.99) + 1), 3.0), float(cnts.max() / max(len(vals), 1))])
    fp = np.array(fp, dtype=float)
    size_ic = [sub["small"], sub["mid"], sub["large"]]
    best_h = max(hz, key=lambda k: hz[k] if np.isfinite(hz[k]) else -9)
    niche = (_bin(abs(corr.get("SUE", 0.0)), (0.2, 0.5)),
             _bin(corr.get("vol_60d", 0.0), (-0.15, 0.15)),
             int(np.nanargmax(size_ic)) if np.isfinite(size_ic).any() else 1,
             0 if best_h in (5, 10) else (1 if best_h == 20 else 2),
             _bin((sub.get("hivol_1", np.nan) - sub.get("hivol_0", np.nan)), (-0.03, 0.03)))
    res.objectives = {
        "predictive": float(np.clip(oos_t, -10, 10)) if np.isfinite(oos_t) else -10.0,
        "stability": stability,
        "simplicity": -expr.complexity(),
        "independence": float(indep),
    }
    res.metrics = {
        "horizon": h, "n_obs": int(np.isfinite(xs).sum()), "n_months": int(np.isfinite(ic).sum()),
        "ic_insample": ic_is, "ic_insample_t": t_stat(ic, ov), "direction": d_full,
        "oos_ic": oos_mean, "oos_ic_t": oos_t, "oos_months": int(np.isfinite(signed).sum()), "folds": folds,
        "incremental_oos_ic": float(np.nanmean(inc_signed)) if np.isfinite(inc_signed).any() else float("nan"),
        "incremental_oos_t": t_stat(inc_signed, ov),
        "gross_top_quintile": gross_top, "net_top_quintile": net_top, "long_short": ls,
        "cost_drag": float(np.nanmean(cost[top])) if top.any() else float("nan"),
        "year_positive_share": year_pos, "fold_positive_share": fold_pos,
        "ic_by_year": {int(k): float(v_) for k, v_ in yr_ic.items()},
        "ic_by_horizon": {int(k): (float(v_) if np.isfinite(v_) else None) for k, v_ in hz.items()},
        "ic_by_size": dict(zip(("small", "mid", "large"), size_ic)),
        "ic_by_regime": {k: sub.get(k) for k in ("hivol_1", "hivol_0", "bull_1", "bull_0")},
        "corr_existing": corr, "quintile_profile": [float(q) for q in qp],
        "complexity": expr.complexity(), **expr.summary(),
    }
    res.fingerprint = fp
    res.niche = niche
    res.eval_seconds += time.perf_counter() - t0
    return res


def evaluate_candidate(expr: Expression, ds: Dataset, memo: Memo | None = None,
                       st: EvalSettings | None = None) -> EvalResult:
    st = st or EvalSettings()
    x, res = compute_signal(expr, ds, memo, st)
    if res.valid:
        res = score(expr, x, ds, res, st)
    return res


def signal_values(expr: Expression, ds: Dataset) -> np.ndarray:
    return evaluate(expr, ds.ctx, None)
