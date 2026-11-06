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
                   choices=["app", "demo", "init", "collect", "daily", "backtest", "walkforward", "paper", "check", "test"])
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
    elif a.command == "test":
        sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")], cwd=ROOT))


if __name__ == "__main__":
    main()
