"""Predictive metrics on monthly cross-sections (vectorised).

Unit of evaluation: a calendar month of decision dates. Within each month the
signal and the forward excess return are converted to percentile ranks; the
monthly information coefficient (IC) is their Pearson correlation (= Spearman
rank IC). Pooled statistics over subsets (size buckets, sectors, regimes) use
the same within-month ranks, which removes time effects.

Out-of-sample IC (used for selection): months are split into K chronological
folds. For fold k ≥ 1 the signal's DIRECTION is estimated from earlier months
only – after purging months whose labels end within ``embargo`` days of the
fold start – and applied to the fold's months. The sign is the only fitted
parameter, so this is a genuine walk-forward of a fixed formula. Caveat: once
thousands of formulas are screened on these same months they are no longer
"unseen" for the search as a whole – this is why validation adds multiple-
testing corrections, null-search calibration and an untouched holdout.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from stochastic_discovery.integration.dataset import Dataset

MIN_MONTH_OBS = 10


@dataclass
class HorizonView:
    h: int
    idx: np.ndarray  # dataset rows (discovery or holdout), sorted by date
    g: np.ndarray  # month code 0..M-1 per row
    months: np.ndarray  # yyyy*12+m per code
    first_day: np.ndarray  # first decision day per month code
    max_end: np.ndarray  # last label end per month code
    y: np.ndarray
    ry: np.ndarray  # within-month pct rank of y
    res: np.ndarray  # label residualised on the PEAD composite
    rres: np.ndarray  # within-month pct rank of residual label
    cost: np.ndarray
    year: np.ndarray
    size: np.ndarray
    sector: np.ndarray
    regimes: dict


def month_rank(v: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Within-group percentile rank in (0,1]; NaN stays NaN."""
    s = pd.Series(v)
    return s.groupby(g).rank(pct=True).to_numpy()


def view(ds: Dataset, h: int, part: str = "discovery") -> HorizonView:
    key = ("view", h, part)
    if key in ds._rows:
        return ds._rows[key]
    idx = ds.discovery_rows(h) if part == "discovery" else ds.holdout_rows(h)
    months = ds.month[idx]
    uniq, g = np.unique(months, return_inverse=True)
    first_day = np.array([ds.dates[idx][g == k].min() for k in range(len(uniq))]) if len(idx) else np.array([])
    max_end = np.array([ds.label_end[h][idx][g == k].max() for k in range(len(uniq))]) if len(idx) else np.array([])
    y = ds.labels[h][idx]
    res = ds.resid[h][idx]
    v = HorizonView(h, idx, g, uniq, first_day, max_end, y, month_rank(y, g), res, month_rank(res, g),
                    ds.cost_rt[idx], ds.year[idx], ds.ctx.size_bucket[idx], ds.ctx.sector[idx],
                    {k: r[idx] for k, r in ds.regimes.items()})
    ds._rows[key] = v
    return v


def monthly_ic(rx: np.ndarray, ry: np.ndarray, g: np.ndarray, n_months: int, min_n: int = MIN_MONTH_OBS) -> np.ndarray:
    """Per-month Pearson correlation of already-ranked inputs (NaNs dropped pairwise)."""
    ok = np.isfinite(rx) & np.isfinite(ry)
    gg = g[ok]
    a, b = rx[ok], ry[ok]
    cnt = np.bincount(gg, minlength=n_months).astype(float)
    with np.errstate(all="ignore"):
        ma = np.bincount(gg, a, n_months) / cnt
        mb = np.bincount(gg, b, n_months) / cnt
        ac, bc = a - ma[gg], b - mb[gg]
        cov = np.bincount(gg, ac * bc, n_months)
        va = np.bincount(gg, ac * ac, n_months)
        vb = np.bincount(gg, bc * bc, n_months)
        ic = cov / np.sqrt(va * vb)
    ic[(cnt < min_n) | ~np.isfinite(ic)] = np.nan
    return ic


def label_ranks(x: np.ndarray, v: HorizonView) -> tuple[np.ndarray, np.ndarray]:
    """Within-month ranks of the label and residual label among rows where the signal exists (exact Spearman)."""
    m = np.isfinite(x)
    if m.all():
        return v.ry, v.rres
    return month_rank(np.where(m, v.y, np.nan), v.g), month_rank(np.where(m, v.res, np.nan), v.g)


def walk_forward(ic: np.ndarray, first_day: np.ndarray, max_end: np.ndarray, k_folds: int, embargo_days: int,
                 min_train_months: int = 6) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Returns (signed OOS IC per month, direction per month (0 = not OOS), fold records)."""
    M = len(ic)
    signed = np.full(M, np.nan)
    direction = np.zeros(M)
    folds = []
    if M < k_folds * 2:
        return signed, direction, folds
    bounds = np.array_split(np.arange(M), k_folds)
    for f in range(1, k_folds):
        test = bounds[f]
        t0 = first_day[test[0]]
        train = np.flatnonzero((np.arange(M) < test[0]) & (max_end < t0 - embargo_days) & np.isfinite(ic))
        if len(train) < min_train_months:
            continue
        mu = float(np.mean(ic[train]))
        d = 1.0 if mu >= 0 else -1.0
        signed[test] = d * ic[test]
        direction[test] = d
        folds.append({"fold": f, "n_train_months": int(len(train)), "n_test_months": int(len(test)),
                      "purged_months": int(test[0] - len(train) - int(np.sum(~np.isfinite(ic[:test[0]])))),
                      "direction": d, "train_ic": mu, "oos_ic": float(np.nanmean(d * ic[test]))
                      if np.isfinite(ic[test]).any() else float("nan")})
    return signed, direction, folds


def t_stat(series: np.ndarray, overlap: float = 1.0) -> float:
    s = series[np.isfinite(series)]
    if len(s) < 4 or np.std(s, ddof=1) == 0:
        return float("nan")
    return float(np.mean(s) / (np.std(s, ddof=1) / np.sqrt(len(s))) / np.sqrt(max(overlap, 1.0)))


def overlap_factor(h: int) -> float:
    """Approximate number of monthly cohorts sharing return days for an h-session label (≈ h/21)."""
    return max(1.0, h / 21.0)


def pooled_corr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None, min_n: int = 30) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if mask is not None:
        ok &= mask
    if ok.sum() < min_n:
        return float("nan")
    x, y = a[ok], b[ok]
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def quintile_profile(rx: np.ndarray, y_dm: np.ndarray, q: int = 5) -> np.ndarray:
    ok = np.isfinite(rx) & np.isfinite(y_dm)
    b = np.minimum((rx[ok] * q).astype(int), q - 1)
    s = np.bincount(b, y_dm[ok], q)
    c = np.bincount(b, minlength=q)
    with np.errstate(all="ignore"):
        return np.where(c > 0, s / c, np.nan)
