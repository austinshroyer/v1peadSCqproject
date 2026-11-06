"""Research validation: walk-forward, cost stress, variants, sensitivity, DSR, acceptance.

Walk-forward design
-------------------
Folds are chronological (never shuffled). For each test year Y:

* train window  = [Y − train_years, Y − embargo)  – parameters are chosen
  ONLY from backtests run inside this window;
* embargo       = holding_days + 5 sessions between train end and test start,
  so no training trade's 60-day label overlaps the test period (purge) plus a
  5-session embargo;
* test window   = calendar year Y, run with the selected parameters, starting
  flat.

The out-of-sample equity curve is the chain of test-year returns. Every
parameter set evaluated in training counts as a trial in the experiment
ledger (used by the Deflated Sharpe Ratio).
"""
from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from backtesting.engine import BacktestEngine, BacktestResult
from backtesting.metrics import equity_metrics
from config.settings import StrategyConfig
from core.calendar import TradingCalendar
from core.logging_utils import get_logger
from core.signals import build_signals, load_calendar

log = get_logger(__name__)
EULER_GAMMA = 0.5772156649


# --------------------------------------------------------------------------
# Sharpe statistics
# --------------------------------------------------------------------------
def probabilistic_sharpe(sr: float, sr_benchmark: float, n: int, skew: float, kurt: float) -> float:
    """PSR (Bailey & López de Prado 2012); sr in per-period units, kurt = raw kurtosis."""
    if n < 3 or not np.isfinite(sr):
        return float("nan")
    denom = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr ** 2))
    return float(stats.norm.cdf((sr - sr_benchmark) * math.sqrt(n - 1) / denom))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """E[max SR] under the null across N independent trials (per-period units)."""
    if n_trials < 2 or var_sr <= 0:
        return 0.0
    z1 = stats.norm.ppf(1 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1 - 1.0 / (n_trials * math.e))
    return math.sqrt(var_sr) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)


def deflated_sharpe(returns: pd.Series, n_trials: int, trial_sharpes_ann: list[float] | None = None) -> dict:
    """Deflated Sharpe Ratio (Bailey & López de Prado 2014).

    If fewer than two trial Sharpes are recorded, the cross-trial variance is
    approximated by the sampling variance of the SR estimate (flagged).
    """
    r = returns.dropna()
    n = len(r)
    if n < 30 or r.std(ddof=1) == 0:
        return {"dsr": float("nan"), "note": "insufficient data"}
    sr = r.mean() / r.std(ddof=1)
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r, fisher=False))
    note = ""
    if trial_sharpes_ann and len([s for s in trial_sharpes_ann if np.isfinite(s)]) >= 2:
        per = np.array([s for s in trial_sharpes_ann if np.isfinite(s)]) / math.sqrt(252)
        var_sr = float(np.var(per, ddof=1))
    else:
        var_sr = (1 - skew * sr + (kurt - 1) / 4 * sr ** 2) / (n - 1)
        note = "cross-trial SR variance approximated by estimator variance (fewer than 2 recorded trials)"
    sr0 = expected_max_sharpe(max(1, n_trials), var_sr)
    dsr = probabilistic_sharpe(sr, sr0, n, skew, kurt)
    return {"dsr": dsr, "sr_ann": float(sr * math.sqrt(252)), "sr0_ann": float(sr0 * math.sqrt(252)),
            "n_trials": int(n_trials), "psr_vs_zero": probabilistic_sharpe(sr, 0.0, n, skew, kurt),
            "skew": skew, "kurtosis": kurt, "note": note}


# --------------------------------------------------------------------------
# Walk-forward
# --------------------------------------------------------------------------
DEFAULT_GRID = {
    "entry_percentile": [0.80, 0.90],
    "sue_weight": [0.3, 0.5, 0.7],
}


@dataclass
class WalkForwardResult:
    folds: pd.DataFrame
    oos_equity: pd.Series
    oos_benchmark: pd.Series
    oos_metrics: dict
    trials: list[dict] = field(default_factory=list)
    dsr: dict = field(default_factory=dict)


def _grid_configs(base: StrategyConfig, grid: dict[str, list]) -> list[StrategyConfig]:
    keys = list(grid)
    out = []
    for combo in itertools.product(*[grid[k] for k in keys]):
        kw = dict(zip(keys, combo))
        if "sue_weight" in kw:
            kw["ear_weight"] = round(1 - kw["sue_weight"], 6)
        out.append(base.replace(**kw))
    return out


def walk_forward(db_path: Path, base: StrategyConfig, start_year: int | None = None, end_year: int | None = None,
                 train_years: int = 3, grid: dict[str, list] | None = None, select_by: str = "sharpe",
                 progress_cb=None, persist_runs: bool = False) -> WalkForwardResult:
    grid = grid or DEFAULT_GRID
    cal = load_calendar(db_path, base.ear_benchmark)
    hist = cal.sessions[: cal.n_historical]
    configs = _grid_configs(base, grid)
    sig_cache: dict[str, pd.DataFrame] = {}

    def sigs(cfg: StrategyConfig) -> pd.DataFrame:
        h = cfg.signal_hash() + str(cfg.entry_percentile)
        if h not in sig_cache:
            sig_cache[h] = build_signals(db_path, cfg, cal)
        return sig_cache[h]

    base_sig = sigs(base)
    first_sig = base_sig[base_sig["selected"].fillna(False)]["entry_date"].min() if not base_sig.empty else None
    if first_sig is None or pd.isna(first_sig):
        raise ValueError("No selected signals – cannot run walk-forward.")
    y0 = max(pd.Timestamp(first_sig).year + train_years, start_year or 0)
    y1 = min(hist[-1].year, end_year or 9999)
    embargo = base.holding_days + 5
    folds, trials, oos_parts, bench_parts = [], [], [], []
    years = list(range(y0, y1 + 1))
    for k, Y in enumerate(years):
        test_start = hist[hist >= pd.Timestamp(Y, 1, 1)]
        if len(test_start) == 0:
            continue
        test_start = test_start[0]
        ts_i = cal.index_on_or_after(test_start)
        train_end = cal.session(ts_i - embargo)
        train_start = pd.Timestamp(Y - train_years, 1, 1)
        if train_end is None or train_end <= train_start:
            continue
        test_end = hist[hist <= pd.Timestamp(Y, 12, 31)][-1]
        best, best_score, scores = None, -np.inf, []
        for cfg in configs:
            try:
                r = BacktestEngine(db_path, cfg, sigs(cfg), cal).run(train_start, train_end, persist=False)
                sc = r.metrics.get(select_by, float("nan"))
            except Exception as e:
                log.warning("train run failed: %s", e)
                sc = float("nan")
            trials.append({"fold": Y, "phase": "train", "params": {k2: getattr(cfg, k2) for k2 in grid},
                           "sharpe": sc if select_by == "sharpe" else None, "score": sc})
            scores.append(sc)
            if np.isfinite(sc) and sc > best_score:
                best, best_score = cfg, sc
        if best is None:
            best = base
        test = BacktestEngine(db_path, best, sigs(best), cal).run(test_start, test_end, persist=persist_runs,
                                                                   kind="walk_forward_test")
        eq = test.equity["equity"]
        oos_parts.append(eq.pct_change().fillna(0.0))
        bench_parts.append(test.equity["benchmark"].pct_change().fillna(0.0))
        folds.append({"test_year": Y, "train_start": train_start.date(), "train_end": train_end.date(),
                      "test_start": test_start.date(), "test_end": test_end.date(),
                      "selected_params": json.dumps({k2: getattr(best, k2) for k2 in grid}),
                      "train_score": best_score, "test_return": test.metrics.get("total_return"),
                      "test_sharpe": test.metrics.get("sharpe"), "test_trades": test.metrics.get("n_trades", 0),
                      "test_benchmark_return": test.metrics.get("benchmark_total_return")})
        if progress_cb:
            progress_cb((k + 1) / len(years))
    if not oos_parts:
        raise ValueError("Not enough history for a walk-forward split.")
    oos_r = pd.concat(oos_parts).sort_index()
    oos_r = oos_r[~oos_r.index.duplicated()]
    b_r = pd.concat(bench_parts).sort_index()
    b_r = b_r[~b_r.index.duplicated()]
    oos_eq = base.initial_capital * (1 + oos_r).cumprod()
    b_eq = base.initial_capital * (1 + b_r).cumprod()
    m = equity_metrics(oos_eq, base.risk_free_rate)
    dsr = deflated_sharpe(oos_r, len(trials), [t["score"] for t in trials if t["score"] is not None])
    return WalkForwardResult(pd.DataFrame(folds), oos_eq, b_eq, m, trials, dsr)


# --------------------------------------------------------------------------
# Stress, variants, sensitivity
# --------------------------------------------------------------------------
def cost_stress(db_path: Path, cfg: StrategyConfig, start=None, end=None, multipliers=(1.0, 1.5, 2.0),
                signals: pd.DataFrame | None = None, cal: TradingCalendar | None = None) -> pd.DataFrame:
    cal = cal or load_calendar(db_path, cfg.ear_benchmark)
    sig = signals if signals is not None else build_signals(db_path, cfg, cal)
    rows = []
    for m in multipliers:
        c = cfg.replace(cost_multiplier=cfg.cost_multiplier * m)
        r = BacktestEngine(db_path, c, sig, cal).run(start, end, persist=False)
        rows.append({"cost_multiplier": m, "cagr": r.metrics.get("cagr"), "sharpe": r.metrics.get("sharpe"),
                     "total_return": r.metrics.get("total_return"), "max_drawdown": r.metrics.get("max_drawdown"),
                     "total_costs": r.metrics.get("total_costs"), "n_trades": r.metrics.get("n_trades"),
                     "equity": r.equity["equity"]})
    return pd.DataFrame(rows)


def signal_variants(db_path: Path, cfg: StrategyConfig, start=None, end=None, cal: TradingCalendar | None = None) -> dict[str, BacktestResult]:
    cal = cal or load_calendar(db_path, cfg.ear_benchmark)
    out = {}
    for mode in ("composite", "sue_only", "ear_only"):
        c = cfg.replace(signal_mode=mode)
        out[mode] = BacktestEngine(db_path, c, None, cal).run(start, end, persist=False, name=mode)
    return out


def sensitivity(db_path: Path, cfg: StrategyConfig, param: str, values: list, start=None, end=None,
                cal: TradingCalendar | None = None) -> pd.DataFrame:
    cal = cal or load_calendar(db_path, cfg.ear_benchmark)
    rows = []
    for v in values:
        c = cfg.replace(**{param: v})
        r = BacktestEngine(db_path, c, None, cal).run(start, end, persist=False)
        rows.append({param: v, "cagr": r.metrics.get("cagr"), "sharpe": r.metrics.get("sharpe"),
                     "max_drawdown": r.metrics.get("max_drawdown"), "n_trades": r.metrics.get("n_trades"),
                     "avg_positions": r.metrics.get("avg_positions")})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Acceptance criteria
# --------------------------------------------------------------------------
def acceptance_criteria(oos_sharpe: float | None, stress: pd.DataFrame | None, trades: pd.DataFrame | None,
                        buckets: pd.DataFrame | None) -> list[dict]:
    from backtesting.metrics import yearly_profit_share

    out = []
    out.append({"criterion": "Out-of-sample net Sharpe ≥ 0.8",
                "value": oos_sharpe, "passed": bool(oos_sharpe is not None and np.isfinite(oos_sharpe) and oos_sharpe >= 0.8),
                "note": "from walk-forward test folds" if oos_sharpe is not None else "run walk-forward first"})
    if stress is not None and not stress.empty:
        r2 = stress.loc[stress["cost_multiplier"] == 2.0, "total_return"]
        v = float(r2.iloc[0]) if len(r2) else float("nan")
        out.append({"criterion": "Profitable at 2× estimated costs", "value": v, "passed": bool(np.isfinite(v) and v > 0),
                    "note": "total net return at 2× cost"})
    else:
        out.append({"criterion": "Profitable at 2× estimated costs", "value": None, "passed": False,
                    "note": "run cost stress test"})
    share = yearly_profit_share(trades) if trades is not None else pd.Series(dtype=float)
    mx = float(share.max()) if len(share.dropna()) else float("nan")
    out.append({"criterion": "No single year > 30% of total profits", "value": mx,
                "passed": bool(np.isfinite(mx) and mx <= 0.30), "note": "share of positive-year P&L"})
    if buckets is not None and not buckets.empty:
        npos = int((buckets["net_pnl"] > 0).sum())
        out.append({"criterion": "Positive returns in > 1 market-cap bucket", "value": npos, "passed": npos > 1,
                    "note": "buckets with positive net P&L"})
    else:
        out.append({"criterion": "Positive returns in > 1 market-cap bucket", "value": None, "passed": False,
                    "note": "no trades"})
    return out
