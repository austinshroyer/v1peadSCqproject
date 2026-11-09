"""Launching, estimating and resuming discovery runs (CLI and UI share this)."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from stochastic_discovery.config import DiscoveryConfig
from stochastic_discovery.evaluation.candidate_evaluator import EvalSettings, evaluate_candidate
from stochastic_discovery.expressions.evaluator import Memo

ROOT = Path(__file__).resolve().parents[1]


def estimate_cost(ds, cfg: DiscoveryConfig, sample: int = 20) -> dict:
    """Time a sample of random candidates and extrapolate (serial seconds / workers × ~0.8 efficiency)."""
    from stochastic_discovery.engine.discovery_engine import build_grammar
    g = build_grammar(ds, cfg)
    rng = np.random.default_rng(cfg.seed + 99991)
    memo = Memo()
    st = EvalSettings(k_folds=cfg.k_folds, min_coverage=cfg.min_coverage)
    t0 = time.perf_counter()
    for _ in range(sample):
        evaluate_candidate(g.random_expression(rng, cfg.init_method), ds, memo, st)
    per = (time.perf_counter() - t0) / sample
    n_eval = cfg.population_size * (cfg.generations + 1)
    if cfg.max_evaluations:
        n_eval = min(n_eval, cfg.max_evaluations)
    eff = 1.0 if cfg.n_workers <= 1 else 0.8 * cfg.n_workers
    secs = per * n_eval / eff + 3 * (cfg.generations + 1)  # + per-generation bookkeeping
    vs = {}
    if cfg.validation_selection and cfg.generations:
        # time one in-loop validation (statistical stages) on the best of a few random candidates; the
        # backtest stages are not timed – they add roughly 25 s per validation on the demo data
        from stochastic_discovery.validation.pipeline import validate
        best, best_t = None, -np.inf
        for _ in range(8):
            e = g.random_expression(rng, cfg.init_method)
            r = evaluate_candidate(e, ds, memo, st)
            if r.valid and r.objectives["predictive"] > best_t:
                best, best_t = e, r.objectives["predictive"]
        per_val = 0.0
        if best is not None:
            t1 = time.perf_counter()
            validate(ds, best, family_t=np.array([best_t]), n_trials=1, null_maxima=[], min_null_runs=0,
                     n_perm=cfg.vs_permutations, seed=cfg.seed)
            per_val = time.perf_counter() - t1
        per_val += 25.0 if cfg.vs_backtests else 0.0
        n_active = cfg.generations // cfg.vs_every
        n_val = n_active * cfg.vs_candidates  # upper bound: repeat semi-elites are cached, not re-validated
        secs += per_val * n_val
        vs = {"validation_seconds_each": per_val, "max_loop_validations": int(n_val),
              "validation_minutes_max": per_val * n_val / 60}
    if cfg.max_minutes:
        secs = min(secs, cfg.max_minutes * 60)
    return {"seconds_per_candidate": per, "expected_evaluations": int(n_eval), "workers": cfg.n_workers,
            "estimated_minutes": secs / 60, "estimated_db_rows": int(n_eval * 6),
            "n_variables": len(g.var_types), "n_operators": len(g.operators), **vs}


def launch_background(db: Path, cfg: DiscoveryConfig, demo: bool, dataset_name: str = "pead_db",
                      estimate: dict | None = None, null_kind: str | None = None, null_seed: int = 0) -> str:
    """Register a queued run and start it in a detached process (survives Streamlit reruns)."""
    from stochastic_discovery.registry import store
    run_id = f"sade_{time.strftime('%Y%m%d%H%M%S')}_{os.urandom(2).hex()}"
    if null_kind is None:
        store.create_run(db, run_id, cfg.mode, cfg.to_json(), cfg.seed, dataset_name, estimate=estimate)
    log = Path(db).parent.parent / "logs"
    log.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "run.py"), "discover", "--run-id", run_id]
    if null_kind:
        cmd = [sys.executable, str(ROOT / "run.py"), "discover-null", "--null-kind", null_kind,
               "--seed", str(null_seed), "--config-json", cfg.to_json()]
    if demo:
        cmd.append("--demo")
    with open(log / f"{run_id}.log", "w") as fh:
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
    if null_kind is None:
        store.update_run(db, run_id, pid=p.pid)
    return run_id


def run_queued(db: Path, run_id: str, strategy_cfg=None, progress=None):
    """Execute a run registered in ``discovery_runs`` (used by the detached process)."""
    from stochastic_discovery.engine.discovery_engine import DiscoveryEngine
    from stochastic_discovery.integration.data_adapter import load_dataset
    from stochastic_discovery.registry import store
    row = store.get_run(db, run_id)
    if row is None:
        raise ValueError(f"unknown run {run_id}")
    cfg = DiscoveryConfig.from_json(row["config_json"])
    store.update_run(db, run_id, status="building dataset", pid=os.getpid())
    ds = load_dataset(db, strategy_cfg)
    store.update_run(db, run_id, dataset_name=ds.name, dataset_hash=ds.meta.get("dataset_hash", ""),
                     data_version=str(ds.meta.get("data_version", "")))
    return DiscoveryEngine(ds, cfg, db, run_id=run_id, progress=progress, strategy_cfg=strategy_cfg).run()


def stale_runs(db: Path, max_age_s: int = 600) -> list[str]:
    """Runs marked running whose heartbeat is old and whose process is gone (crashed / killed)."""
    from stochastic_discovery.registry import store
    df = store.q(db, "SELECT run_id, pid, heartbeat_at FROM discovery_runs WHERE status IN ('running', 'paused', "
                     "'building dataset', 'queued')")
    out = []
    for r in df.to_dict("records"):
        alive = False
        if r["pid"]:
            try:
                os.kill(int(r["pid"]), 0)
                alive = True
            except (OSError, ValueError):
                alive = False
        if not alive:
            out.append(r["run_id"])
    return out
