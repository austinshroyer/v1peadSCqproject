"""Shared fixtures: a small deterministic synthetic database built once per test session.

No test touches the network. The fixture goes through the real ingestion path
(SEC-shaped JSON → parsers → event builder → DuckDB feature SQL).
"""
from __future__ import annotations

import shutil
import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import StrategyConfig  # noqa: E402
from core.logging_utils import configure_logging  # noqa: E402
from demo.synthetic import DemoSpec, build_demo_database  # noqa: E402

configure_logging("WARNING")


@pytest.fixture(scope="session")
def demo_db(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("db") / "test_demo.duckdb"
    build_demo_database(p, DemoSpec(n_companies=70, start=date(2014, 1, 2), end=date(2021, 12, 31), seed=11))
    return p


@pytest.fixture()
def demo_db_copy(demo_db, tmp_path) -> Path:
    """Writable copy for tests that mutate state (paper trading, ledger)."""
    p = tmp_path / "copy.duckdb"
    shutil.copy(demo_db, p)
    return p


@pytest.fixture()
def cfg() -> StrategyConfig:
    # thinner window requirements so the small fixture produces trades
    return StrategyConfig(min_window_obs=10, entry_percentile=0.8)
