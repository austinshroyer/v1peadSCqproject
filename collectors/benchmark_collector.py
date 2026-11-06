"""Benchmark prices (IWM by default, plus optional extras such as SPY).

Benchmarks are stored in their own table so the trading calendar (derived
from benchmark sessions) and the EAR benchmark returns are never confused
with universe constituents.
"""
from __future__ import annotations

from pathlib import Path

from collectors.price_collector import PriceCollector
from core.logging_utils import get_logger

log = get_logger(__name__)


def update_benchmarks(db_path: Path, raw_dir: Path, tickers: list[str], history_start: str = "2005-01-01") -> dict:
    pc = PriceCollector(db_path, raw_dir)
    return pc.update(tickers, history_start=history_start, table="benchmark_prices")
