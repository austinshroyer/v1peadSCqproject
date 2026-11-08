"""Bridge to the existing PEAD backtester (no separate execution simulator).

A discovered signal is tested the same way the AI Research Lab tests a
hypothesis: it is added as an extra, trailing-window z-scored component of the
PEAD composite (``core.signals.standardize(extra=…)``) and the standard
``BacktestEngine`` runs entries, exits, sizing, risk controls and the cost
model. The baseline is the unmodified composite over the same period and at
the same cost multiplier, so validation can judge the candidate by what it
ADDS (augmented − base) rather than by whether the whole strategy is profitable.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtesting.engine import BacktestEngine
from config.settings import StrategyConfig
from core.signals import compute_event_base, load_calendar, standardize
from stochastic_discovery.expressions.evaluator import evaluate
from stochastic_discovery.expressions.expression_tree import Expression
from stochastic_discovery.integration.dataset import Dataset


def candidate_series(ds: Dataset, expr: Expression, direction: float) -> pd.Series:
    x = evaluate(expr, ds.ctx, None)
    return pd.Series(direction * x, index=ds.frame["event_id"].to_numpy())


def augmented_backtests(db: Path, ds: Dataset, expr: Expression, direction: float, start, end,
                        cfg: StrategyConfig | None = None, weight: float = 0.5,
                        cost_multipliers: tuple[float, ...] = (1.0, 2.0), persist_name: str | None = None) -> dict:
    cfg = cfg or StrategyConfig()
    cal = load_calendar(db, cfg.ear_benchmark)
    base = compute_event_base(db, cfg, cal)
    s = candidate_series(ds, expr, direction)
    base["cand_feature"] = base["event_id"].map(s)
    aug = standardize(base, cfg, extra={"cand_feature": weight})
    plain = standardize(base, cfg)
    keys = ("sharpe", "cagr", "total_return", "max_drawdown", "n_trades")
    out = {"start": str(pd.Timestamp(start).date()), "end": str(pd.Timestamp(end).date()), "weight": weight}
    for m in cost_multipliers:
        c = cfg.replace(cost_multiplier=m)
        rb = BacktestEngine(db, c, plain, cal).run(start, end, persist=False, name="sade_base")
        persist = persist_name is not None and m == 1.0
        r = BacktestEngine(db, c, aug, cal).run(start, end, persist=persist, kind="sade_candidate",
                                                name=persist_name or "sade_aug")
        out[f"base_{m:g}x"] = {k: rb.metrics.get(k) for k in keys}
        out[f"aug_{m:g}x"] = {k: r.metrics.get(k) for k in keys}
        ta, tb = out[f"aug_{m:g}x"]["total_return"], out[f"base_{m:g}x"]["total_return"]
        out[f"improvement_{m:g}x"] = (float(ta - tb) if ta is not None and tb is not None
                                      and np.isfinite(ta) and np.isfinite(tb) else float("nan"))
        if m == 1.0:
            ra = r.equity["equity"].pct_change()
            rp = rb.equity["equity"].pct_change()
            ex = (ra - rp.reindex(ra.index)).dropna()
            out["aug_returns"] = ra.dropna()
            out["excess_returns"] = ex  # daily augmented − base: the candidate's contribution
            sd = float(ex.std(ddof=1)) if len(ex) > 1 else float("nan")
            out["excess_sharpe"] = float(ex.mean() / sd * np.sqrt(252)) if sd and np.isfinite(sd) and sd > 0 else float("nan")
            out["run_id"] = r.run_id if persist else None
    out["base"] = out.get("base_1x") or next(v for k, v in out.items() if k.startswith("base_"))
    return out
