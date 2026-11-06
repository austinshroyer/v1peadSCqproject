"""Fill simulator for paper trading.

Paper trading uses exactly the same fill function as the backtester
(``core.simulation.simulate_fill``) so that simulated forward performance is
directly comparable with historical tests. Every fill row is stored with
``simulated = TRUE``; there is no code path that sends orders to a broker.

Future broker adapters (Alpaca, Interactive Brokers) should implement the
``BrokerAdapter`` protocol below and be reconciled against the same ledger.
"""
from __future__ import annotations

from typing import Protocol

from core.simulation import Fill, Order, simulate_fill  # noqa: F401


class BrokerAdapter(Protocol):  # pragma: no cover - interface only
    name: str

    def submit(self, order: Order) -> str: ...

    def fills_since(self, since_iso: str) -> list[Fill]: ...

    def positions(self) -> dict[str, float]: ...
