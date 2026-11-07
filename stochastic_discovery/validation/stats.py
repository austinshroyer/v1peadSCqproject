"""Statistical tools for validating discovered signals – with their assumptions stated.

* ``block_bootstrap_ci`` – circular block bootstrap of a monthly IC series.
  Assumes stationarity and that dependence dies out within one block
  (block ≈ label horizon in months + 1). Under-covers if regimes shift.
* ``permutation_pvalue`` – shuffles the signal WITHIN each month (preserves
  the time structure of returns and the cross-sectional distribution of the
  signal). Tests "no cross-sectional association" for ONE fixed formula; it
  does not account for the search that found the formula.
* ``bh_threshold`` / ``by_threshold`` – Benjamini–Hochberg FDR control is valid
  under independence or positive regression dependence (PRDS); candidate
  signals are positively correlated, which BH tolerates, but arbitrary
  dependence needs Benjamini–Yekutieli (reported as the stricter variant).
* ``bonferroni`` – family-wise error bound, very conservative for correlated
  candidates, reported for reference.
* p-values from IC t-statistics use a normal approximation with an
  overlap-adjusted standard error (monthly cohorts with h-session labels
  overlap ≈ h/21 months); this is not a full Newey–West correction.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from stochastic_discovery.evaluation.predictive_metrics import month_rank, monthly_ic


def p_from_t(t: float) -> float:
    """One-sided p-value (direction is learned out-of-sample, so the alternative is IC > 0)."""
    return float(1 - stats.norm.cdf(t)) if np.isfinite(t) else 1.0


def block_bootstrap_ci(series: np.ndarray, block: int, n_boot: int = 2000, alpha: float = 0.05,
                       seed: int = 0) -> tuple[float, float, float]:
    s = series[np.isfinite(series)]
    n = len(s)
    if n < 6:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    block = int(max(1, min(block, n)))
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    means = s[idx.reshape(n_boot, -1)[:, :n]].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(s.mean()), float(lo), float(hi)


def permutation_pvalue(x: np.ndarray, ry: np.ndarray, g: np.ndarray, n_months: int, direction: np.ndarray,
                       n_perm: int = 300, seed: int = 0) -> tuple[float, float]:
    """Mean signed monthly IC vs its within-month permutation distribution. Returns (observed, p)."""
    rng = np.random.default_rng(seed)
    rx = month_rank(x, g)
    obs = float(np.nanmean(direction * monthly_ic(rx, ry, g, n_months)))
    order = np.argsort(g, kind="stable")
    bounds = np.flatnonzero(np.r_[True, g[order][1:] != g[order][:-1], True])
    null = np.empty(n_perm)
    perm = order.copy()
    for k in range(n_perm):
        for a, b in zip(bounds[:-1], bounds[1:]):
            seg = perm[a:b]
            perm[a:b] = seg[rng.permutation(len(seg))]
        xp = np.empty_like(x)
        xp[order] = x[perm]
        null[k] = np.nanmean(direction * monthly_ic(month_rank(xp, g), ry, g, n_months))
    p = (1 + np.sum(null >= obs)) / (1 + n_perm)
    return obs, float(p)


def bh_threshold(pvals: np.ndarray, q: float = 0.10) -> float:
    """Largest p-value declared significant by Benjamini–Hochberg (0 if none)."""
    p = np.sort(np.asarray(pvals, dtype=float))
    m = len(p)
    if m == 0:
        return 0.0
    ok = p <= q * np.arange(1, m + 1) / m
    return float(p[np.flatnonzero(ok).max()]) if ok.any() else 0.0


def by_threshold(pvals: np.ndarray, q: float = 0.10) -> float:
    m = len(pvals)
    c = np.sum(1.0 / np.arange(1, m + 1)) if m else 1.0
    return bh_threshold(pvals, q / c)


def bonferroni(p: float, m: int) -> float:
    return float(min(1.0, p * max(m, 1)))


def ic_deflated_sharpe(ic_series: np.ndarray, n_trials: int, trial_t: np.ndarray | None = None) -> dict:
    """Deflated Sharpe applied to the monthly OOS IC series (an IC 'return' stream).

    Approximation used when no strategy backtest exists (e.g. synthetic data):
    the cross-trial variance of Sharpe ratios is estimated from the
    t-statistics of all screened candidates when available.
    """
    from backtesting.validation import expected_max_sharpe, probabilistic_sharpe
    s = ic_series[np.isfinite(ic_series)]
    n = len(s)
    if n < 12 or np.std(s, ddof=1) == 0:
        return {"dsr": float("nan"), "note": "insufficient months"}
    sr = float(s.mean() / s.std(ddof=1))
    sk, ku = float(stats.skew(s)), float(stats.kurtosis(s, fisher=False))
    if trial_t is not None and np.isfinite(trial_t).sum() >= 2:
        var_sr = float(np.var(trial_t[np.isfinite(trial_t)] / np.sqrt(n), ddof=1))
        note = "cross-trial SR variance from screened candidates' t-stats"
    else:
        var_sr = (1 - sk * sr + (ku - 1) / 4 * sr ** 2) / (n - 1)
        note = "cross-trial SR variance approximated by estimator variance"
    sr0 = expected_max_sharpe(max(1, n_trials), var_sr)
    return {"dsr": probabilistic_sharpe(sr, sr0, n, sk, ku), "sr_monthly": sr, "sr0_monthly": float(sr0),
            "n_trials": int(n_trials), "n_months": n, "note": note}
