"""Bulk validation: run the standard stages 1–8 on the top-N candidates by OOS t.

Nothing here changes how a candidate is judged – each one goes through
``validate_candidate`` exactly as a single validation would. Multiple-testing
corrections already count every scored candidate as a trial, so validating
more of them does not add trials. The one-shot holdout is never run here: it
stays a manual, named-person action per candidate.

``select_batch`` picks candidates in descending OOS t from the same pool the
Validation centre offers, optionally

* skipping candidates that already have a validation attempt, and
* skipping near-duplicates: a candidate whose signal has |Spearman ρ| above
  ``max_corr`` with one already chosen (over discovery rows) is left out, so N
  slots cover N different signals rather than one signal at several horizons.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from stochastic_discovery.expressions.evaluator import evaluate
from stochastic_discovery.expressions.parser import parse_expression
from stochastic_discovery.integration.dataset import Dataset

ELIGIBLE = ("interesting", "novelty_archived", "evaluated", "under_validation", "validation_failed",
            "validation_passed")


@dataclass
class BatchSelection:
    chosen: pd.DataFrame
    skipped: list[dict] = field(default_factory=list)  # {candidate_id, formula, reason}


def candidate_pool(db: Path, run_id: str | None = None) -> pd.DataFrame:
    """Validation-eligible candidates (real searches only), best OOS t first; optionally one run's only."""
    from stochastic_discovery.registry import store
    ph = ", ".join("?" * len(ELIGIBLE))
    pool = store.q(db, f"""SELECT c.candidate_id, c.run_id, c.formula, c.sexpr, c.horizon, c.predictive, c.status,
                                  (SELECT COUNT(DISTINCT attempt) FROM validation_results v
                                   WHERE v.candidate_id = c.candidate_id) AS n_attempts
                           FROM candidate_signals c
                           WHERE c.valid AND c.duplicate_of IS NULL AND NOT c.is_null AND c.status IN ({ph})
                             AND c.predictive IS NOT NULL
                           ORDER BY c.predictive DESC, c.candidate_id""", list(ELIGIBLE))
    return pool if run_id is None else pool[pool["run_id"] == run_id].reset_index(drop=True)


def _rank_signal(ds: Dataset, sexpr: str, horizon: int, rows: np.ndarray) -> np.ndarray:
    x = evaluate(parse_expression(sexpr, int(horizon)), ds.ctx, None)[rows]
    return pd.Series(x).rank().to_numpy()


def _abs_spearman(a: np.ndarray, b: np.ndarray, min_n: int = 30) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < min_n:
        return 0.0
    x, y = a[ok], b[ok]
    if np.std(x) == 0 or np.std(y) == 0:
        return 0.0
    return float(abs(np.corrcoef(x, y)[0, 1]))


def select_batch(db: Path, ds: Dataset, n: int, skip_validated: bool = True, max_corr: float | None = 0.9,
                 pool: pd.DataFrame | None = None) -> BatchSelection:
    """Top-``n`` candidates by OOS t after the optional skips (see module docstring)."""
    pool = candidate_pool(db) if pool is None else pool
    rows = ds.discovery_eval_rows()
    chosen, skipped, sigs = [], [], []
    for r in pool.itertuples(index=False):
        if len(chosen) >= n:
            break
        if skip_validated and (r.n_attempts or 0) > 0:
            skipped.append({"candidate_id": r.candidate_id, "formula": r.formula, "reason": "already validated"})
            continue
        if max_corr is not None:
            try:
                s = _rank_signal(ds, r.sexpr, r.horizon, rows)
            except Exception as e:  # unparsable or unevaluable: validation would fail the same way
                skipped.append({"candidate_id": r.candidate_id, "formula": r.formula, "reason": f"cannot evaluate: {e}"})
                continue
            hit = next(((cid, rho) for cid, sg in sigs if (rho := _abs_spearman(s, sg)) > max_corr), None)
            if hit:
                skipped.append({"candidate_id": r.candidate_id, "formula": r.formula,
                                "reason": f"|ρ| {hit[1]:.2f} with {hit[0]}"})
                continue
            sigs.append((r.candidate_id, s))
        chosen.append(r._asdict())
    return BatchSelection(pd.DataFrame(chosen, columns=pool.columns), skipped)


def validate_batch(db: Path, candidate_ids: list[str], ds: Dataset, actor: str, strategy_cfg=None,
                   min_null_runs: int = 3, progress: Callable[[float, str], None] | None = None,
                   on_result: Callable[[dict], None] | None = None) -> pd.DataFrame:
    """Validate candidates one by one; an error on one is recorded and the batch continues."""
    from stochastic_discovery.registry import store
    from stochastic_discovery.validation.pipeline import validate_candidate
    out = []
    n = len(candidate_ids)
    for i, cid in enumerate(candidate_ids):
        c = store.candidate(db, cid) or {}
        label = (c.get("formula") or cid)[:80]

        def sub(f, i=i, label=label):
            if progress:
                progress((i + min(max(f, 0.0), 1.0)) / max(n, 1), f"{i + 1}/{n} · {label}")

        sub(0.0)
        t0 = time.time()
        row = {"candidate_id": cid, "formula": c.get("formula"), "horizon": c.get("horizon"),
               "oos_t": c.get("predictive"), "passed": False, "failed_stages": "", "error": None}
        try:
            rep = validate_candidate(db, cid, ds, actor, strategy_cfg, min_null_runs=min_null_runs, progress=sub)
            row.update(passed=bool(rep.passed), failed_stages=", ".join(rep.failed), attempt=rep.attempt)
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"
        row["seconds"] = round(time.time() - t0, 1)
        out.append(row)
        if on_result:
            on_result(row)
    if progress:
        progress(1.0, f"{n}/{n} done")
    return pd.DataFrame(out, columns=["candidate_id", "formula", "horizon", "oos_t", "passed", "failed_stages",
                                      "error", "attempt", "seconds"])
