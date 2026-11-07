"""Bridge to the existing PEAD backtester (no separate execution simulator).

A discovered signal is tested the same way the AI Research Lab tests a
hypothesis: it is added as an extra, trailing-window z-scored component of the
PEAD composite (``core.signals.standardize(extra=…)``) and the standard
``BacktestEngine`` runs entries, exits, sizing, risk controls and the cost
model. The baseline is the unmodified composite over the same period.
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
    out = {"start": str(pd.Timestamp(start).date()), "end": str(pd.Timestamp(end).date()), "weight": weight}
    rb = BacktestEngine(db, cfg, plain, cal).run(start, end, persist=False, name="sade_base")
    out["base"] = {k: rb.metrics.get(k) for k in ("sharpe", "cagr", "total_return", "max_drawdown", "n_trades")}
    for m in cost_multipliers:
        c = cfg.replace(cost_multiplier=m)
        persist = persist_name is not None and m == 1.0
        r = BacktestEngine(db, c, aug, cal).run(start, end, persist=persist, kind="sade_candidate",
                                                name=persist_name or "sade_aug")
        out[f"aug_{m:g}x"] = {k: r.metrics.get(k) for k in ("sharpe", "cagr", "total_return", "max_drawdown",
                                                            "n_trades")}
        if m == 1.0:
            out["aug_returns"] = r.equity["equity"].pct_change().dropna()
            out["run_id"] = r.run_id if persist else None
    return out
