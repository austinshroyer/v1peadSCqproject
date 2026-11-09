#!/usr/bin/env python3
"""PEAD Research Terminal – single entry point.

    python run.py                    launch the dashboard (builds the demo DB on first launch)
    python run.py demo [--companies N]   (re)build the synthetic demo database
    python run.py init               create / migrate the real database
    python run.py collect [--max-companies N]   initial SEC + price collection (needs SEC_USER_AGENT)
    python run.py daily [--demo] [--steps sec,prices,...]   run the idempotent daily pipeline
    python run.py backtest [--demo] [--start YYYY-MM-DD] [--end ...] [--mode composite|sue_only|ear_only]
    python run.py walkforward [--demo]
    python run.py paper [--demo] [--create] [--reset] [--start-date YYYY-MM-DD]
    python run.py check [--demo]     data-integrity checks
    python run.py test               run the automated test suite
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PY = ROOT / ".venv" / "bin" / "python"


def _ensure_env() -> None:
    """Re-exec inside the project virtualenv if dependencies are missing from this interpreter."""
    try:
        import duckdb  # noqa: F401
        import pandas  # noqa: F401
        import streamlit  # noqa: F401
    except ImportError:
        if VENV_PY.exists() and Path(sys.executable).resolve() != VENV_PY.resolve():
            os.execv(str(VENV_PY), [str(VENV_PY), *sys.argv])
        sys.exit("Dependencies missing. Run:  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt")


def main() -> None:
    _ensure_env()
    sys.path.insert(0, str(ROOT))
    from config.settings import default_strategy_config, load_settings
    from core.database import init_db
    from core.logging_utils import configure_logging

    p = argparse.ArgumentParser(description="PEAD small-cap research & paper-trading system")
    p.add_argument("command", nargs="?", default="app",
                   choices=["app", "demo", "init", "collect", "daily", "backtest", "walkforward", "paper", "check", "test",
                            "discover", "discover-null", "sade-validate", "sade-holdout", "sade-estimate",
                            "sade-benchmark"])
    p.add_argument("--demo", action="store_true", help="operate on the synthetic demo database")
    p.add_argument("--companies", type=int, default=250)
    p.add_argument("--max-companies", type=int)
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--mode", default="composite")
    p.add_argument("--steps")
    p.add_argument("--create", action="store_true")
    p.add_argument("--reset", action="store_true")
    p.add_argument("--start-date")
    p.add_argument("--port", default="8501")
    # Stochastic Alpha Discovery Engine (S-ADE)
    p.add_argument("--run-id", help="S-ADE: execute a queued run")
    p.add_argument("--sade-mode", default="evolutionary", choices=["exploratory", "evolutionary"])
    p.add_argument("--pop", type=int)
    p.add_argument("--gens", type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--max-minutes", type=float)
    p.add_argument("--null-kind", default="label_permutation")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--candidate")
    p.add_argument("--validation-selection", action="store_true",
                   help="discover / discover-null: validation-guided elitism (validate the top semi-elites each "
                        "generation and keep the best validation scores as elites; slow)")
    p.add_argument("--vs-n", type=int, default=10, help="semi-elites validated per generation")
    p.add_argument("--vs-keep", type=int, default=3, help="validated elites carried forward")
    p.add_argument("--vs-every", type=int, default=1, help="run the validation step every N generations")
    p.add_argument("--vs-backtests", action="store_true", help="include backtest stages in in-loop validation")
    p.add_argument("--top", type=int, help="sade-validate: validate the top N candidates by OOS t, one by one")
    p.add_argument("--include-validated", action="store_true",
                   help="sade-validate --top: also re-validate candidates that already have an attempt")
    p.add_argument("--max-corr", type=float, default=0.9,
                   help="sade-validate --top: skip a candidate whose |Spearman rho| with one already chosen "
                        "exceeds this (use 1 to keep near-duplicates)")
    p.add_argument("--actor", default="")
    p.add_argument("--config-json")
    a = p.parse_args()

    s = load_settings()
    configure_logging(s.log_level, s.log_dir)
    db = s.demo_db_path if a.demo else s.db_path

    if a.command == "app":
        init_db(s.db_path)
        if not s.demo_db_path.exists():
            print("First launch: building the synthetic demo database (~1 minute)…")
            from demo.synthetic import DemoSpec, build_demo_database
            build_demo_database(s.demo_db_path, DemoSpec(n_companies=a.companies))
        cmd = [sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "main.py"), "--server.port", a.port]
        print("Launching dashboard:", " ".join(cmd))
        sys.exit(subprocess.call(cmd, cwd=ROOT))
    if a.command == "demo":
        from demo.synthetic import DemoSpec, build_demo_database
        print(build_demo_database(s.demo_db_path, DemoSpec(n_companies=a.companies)))
    elif a.command == "init":
        print("schema version", init_db(s.db_path), "at", s.db_path)
    elif a.command == "collect":
        from pipeline.daily import initial_collect
        r = initial_collect(s, progress=lambda m, f: print(f"[{f:5.0%}] {m}"), max_companies=a.max_companies)
        for k, v in r["steps"].items():
            print(f"{k:10s} {v['status']}  {v['detail'][:150]}")
    elif a.command == "daily":
        from pipeline.daily import run_daily
        r = run_daily(s, progress=lambda m, f: print(f"[{f:5.0%}] {m}"), demo=a.demo,
                      steps=a.steps.split(",") if a.steps else None)
        for k, v in r["steps"].items():
            print(f"{k:10s} {v['status']}  {v['detail'][:200]}")
    elif a.command == "backtest":
        from backtesting.engine import BacktestEngine
        cfg = default_strategy_config(s).replace(signal_mode=a.mode)
        r = BacktestEngine(db, cfg).run(a.start, a.end, name=f"cli {a.mode}")
        print("run", r.run_id)
        for c in r.caveats:
            print("CAVEAT:", c)
        for k in ("total_return", "cagr", "sharpe", "max_drawdown", "n_trades", "hit_rate", "avg_positions",
                  "benchmark_cagr", "excess_cagr"):
            print(f"  {k:18s} {r.metrics.get(k)}")
    elif a.command == "walkforward":
        from backtesting.validation import walk_forward
        r = walk_forward(db, default_strategy_config(s), progress_cb=lambda f: print(f"  {f:.0%}"))
        print(r.folds.to_string())
        print("OOS:", {k: round(v, 4) for k, v in r.oos_metrics.items() if isinstance(v, float)})
        print("DSR:", r.dsr)
    elif a.command == "paper":
        from paper_trading.engine import PaperTradingEngine
        eng = PaperTradingEngine(db, s.paper_account_id)
        if a.reset:
            eng.reset(default_strategy_config(s), a.start_date)
        elif a.create or eng.account() is None:
            eng.create_account(default_strategy_config(s), a.start_date)
        print(eng.run())
    elif a.command == "check":
        from core.data_validation import run_all_checks
        for r in run_all_checks(db):
            print(f"{r.status:5s} {r.severity:8s} {r.name:40s} {r.n_issues:8d}  {r.detail}")
    elif a.command in ("discover", "discover-null", "sade-validate", "sade-holdout", "sade-estimate", "sade-benchmark"):
        init_db(db)
        _sade(a, db, default_strategy_config(s))
    elif a.command == "test":
        sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")], cwd=ROOT))


def _sade(a, db, strategy_cfg) -> None:
    """Stochastic Alpha Discovery Engine commands (research only – nothing here trades)."""
    import json

    from stochastic_discovery.config import DiscoveryConfig, mode_preset
    from stochastic_discovery.integration.data_adapter import load_dataset

    prog = lambda m, f: print(f"[{f:5.0%}] {m}", flush=True)  # noqa: E731

    def cfg_from_args():
        if a.config_json:
            return DiscoveryConfig.from_json(a.config_json)
        over = {k: v for k, v in {"population_size": a.pop, "generations": a.gens, "seed": a.seed,
                                  "n_workers": a.workers, "max_minutes": a.max_minutes}.items() if v is not None}
        if a.validation_selection:
            over.update(validation_selection=True, vs_candidates=a.vs_n, vs_elites=a.vs_keep, vs_every=a.vs_every,
                        vs_backtests=a.vs_backtests)
        return mode_preset(a.sade_mode, **over)

    if a.command == "discover" and a.run_id:
        from stochastic_discovery.runner import run_queued
        r = run_queued(db, a.run_id, strategy_cfg, prog)
    elif a.command == "discover":
        from stochastic_discovery.engine.discovery_engine import DiscoveryEngine
        ds = load_dataset(db, strategy_cfg, progress=prog)
        r = DiscoveryEngine(ds, cfg_from_args(), db, progress=prog, strategy_cfg=strategy_cfg).run()
    elif a.command == "discover-null":
        from stochastic_discovery.validation.null_experiments import run_null_experiment
        ds = load_dataset(db, strategy_cfg, progress=prog)
        for k in range(a.runs):
            out = run_null_experiment(ds, a.null_kind, cfg_from_args(), db, seed=a.seed + k, progress=prog)
            print(json.dumps({x: out[x] for x in ("kind", "run_id", "max_predictive", "n_scored", "n_interesting",
                                                  "n_pass_statistical_validation")}))
        return
    elif a.command == "sade-estimate":
        from stochastic_discovery.runner import estimate_cost
        print(json.dumps(estimate_cost(load_dataset(db, strategy_cfg, progress=prog), cfg_from_args()), indent=2))
        return
    elif a.command == "sade-validate" and a.top:
        from stochastic_discovery.validation.batch import select_batch, validate_batch
        ds = load_dataset(db, strategy_cfg)
        from stochastic_discovery.validation.batch import candidate_pool
        sel = select_batch(db, ds, a.top, skip_validated=not a.include_validated,
                           max_corr=a.max_corr if a.max_corr < 1 else None,
                           pool=candidate_pool(db, a.run_id))  # --run-id limits the batch to one run
        for sk in sel.skipped:
            print(f"skip  {sk['candidate_id']}  ({sk['reason']})  {str(sk['formula'])[:70]}")
        if sel.chosen.empty:
            print("no candidates to validate")
            return
        res = validate_batch(db, sel.chosen["candidate_id"].tolist(), ds, a.actor or "cli", strategy_cfg,
                             progress=lambda f, m: print(f"[{f:5.0%}] {m}", flush=True),
                             on_result=lambda r: print(f"{'PASS' if r['passed'] else 'FAIL'}  t {r['oos_t']:5.2f}  "
                                                       f"{str(r['formula'])[:70]}  "
                                                       f"{r['error'] or r['failed_stages']}", flush=True))
        print(f"{int(res['passed'].sum())} of {len(res)} passed stages 1–8 (holdout not run)")
        return
    elif a.command == "sade-validate":
        from stochastic_discovery.validation.pipeline import validate_candidate
        rep = validate_candidate(db, a.candidate, load_dataset(db, strategy_cfg), a.actor or "cli", strategy_cfg)
        for k, v in rep.stages.items():
            print(f"{'PASS' if v.get('passed') else 'FAIL'}  {k:22s} {v.get('reason', '')}")
        print("pre-holdout:", "PASSED – holdout unlocked" if rep.passed else "failed: " + ", ".join(rep.failed))
        return
    elif a.command == "sade-holdout":
        from stochastic_discovery.validation.pipeline import run_holdout
        print(json.dumps(run_holdout(db, a.candidate, load_dataset(db, strategy_cfg), a.actor, strategy_cfg),
                         indent=2, default=str))
        return
    elif a.command == "sade-benchmark":
        from stochastic_discovery.benchmark import run_benchmark
        print(json.dumps(run_benchmark(seed=a.seed, population=a.pop or 80, generations=a.gens or 10), indent=2))
        return
    print(f"run {r.run_id}: {r.status} · generations {r.generations_done} · evaluated {r.n_evaluated} · "
          f"new trials {r.n_new_trials} · duplicates {r.n_duplicates} · archive {r.archive_size} · "
          f"elite cells {r.elite_cells} · {r.seconds:.0f}s")
    for b in r.best[:10]:
        print(f"  pred {b['predictive']:6.2f}  nov {b['novelty']:.2f}  {b['status']:17s} {b['formula'][:100]}")


if __name__ == "__main__":
    main()
