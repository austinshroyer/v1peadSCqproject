"""Synthetic discovery benchmark (deterministic).

Runs the engine on (a) a dataset with a planted relationship
R(t+20) = 0.3·(SUE × RelVolume) + ε and (b) a matching dataset with no
relationship, then reports:

* recovery – rank correlation between the best discovered signal and the true
  signal, and whether the true structure (both SUE and RelVolume) was found;
* false discoveries – how many top candidates pass the statistical validation
  stages on the null dataset (should be 0);
* novelty preservation – archived candidates that are NOT among the best
  performers (kept for being different, not for being good);
* signal vs noise – best OOS t on planted vs null data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from stochastic_discovery.config import DiscoveryConfig
from stochastic_discovery.engine.discovery_engine import DiscoveryEngine
from stochastic_discovery.expressions.evaluator import evaluate
from stochastic_discovery.expressions.parser import parse_expression
from stochastic_discovery.integration.synthetic import build_synthetic
from stochastic_discovery.validation.null_experiments import summarize


def _rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    return float(pd.Series(a[m]).rank().corr(pd.Series(b[m]).rank())) if m.sum() > 30 else float("nan")


def run_benchmark(seed: int = 3, population: int = 80, generations: int = 10, data_seed: int = 7) -> dict:
    cfg = DiscoveryConfig(population_size=population, generations=generations, seed=seed, novelty_weight=0.2)
    out: dict = {}
    for kind in ("planted", "null"):
        ds = build_synthetic(kind, seed=data_seed)
        summ = DiscoveryEngine(ds, cfg).run()
        truth = ds.ctx.variables["sue"] * ds.ctx.variables["rel_volume"]
        rows = ds.discovery_eval_rows()
        best = summ.best
        corr = []
        for b in best:
            x = evaluate(parse_expression(b["sexpr"]), ds.ctx)
            corr.append(abs(_rank_corr(x[rows], truth[rows])))
        stats = summarize(summ, ds, top_k=5)
        out[kind] = {
            "best_formula": best[0]["formula"] if best else None,
            "best_predictive": best[0]["predictive"] if best else None,
            "best_corr_with_truth": corr[0] if corr else None,
            "max_corr_with_truth_top10": max(corr) if corr else None,
            "found_both_true_inputs": any({"sue", "rel_volume"} <= set(parse_expression(b["sexpr"]).root.variables())
                                          for b in best[:10]),
            "n_scored": summ.n_new_trials,
            "n_pass_statistical_validation": stats["n_pass_statistical_validation"],
            "archive_size": summ.archive_size, "elite_cells": summ.elite_cells,
            "history_best": [h["best_predictive"] for h in summ.history],
        }
        if kind == "planted":
            out["true_signal_predictive"] = None
            from stochastic_discovery.evaluation.candidate_evaluator import evaluate_candidate
            r = evaluate_candidate(parse_expression("(mul rel_volume sue)@20"), ds)
            out["true_signal_predictive"] = r.objectives.get("predictive")
    return out
