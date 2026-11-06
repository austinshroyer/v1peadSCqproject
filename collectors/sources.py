"""Data-source registry.

Each external provider is described by a ``DataSource`` with the capabilities
it supplies. The pipeline and the UI ask the registry which sources are
configured instead of hard-coding providers, so a new vendor only needs a
collector plus one registry entry.

Sources
-------
* ``sec_edgar`` – filings, XBRL fundamentals, announcement timestamps, shares
  (primary, point-in-time; always used).
* ``yahoo``     – daily prices, adjusted closes, splits (default price source).
* ``fmp``       – Financial Modeling Prep, the market-data vendor behind
  CapEdge: consensus EPS/revenue estimates, vendor earnings dates and forward
  earnings calendar, company profiles (sector, ETF/ADR/fund flags), historical
  market cap, optional prices, delisted-company list. Requires ``FMP_API_KEY``.
* ``capedge``   – listed for transparency: CapEdge has no public API, so it is
  served through its underlying sources (EDGAR + FMP).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

CAPABILITIES = ("filings", "fundamentals", "announcement_times", "shares_outstanding", "prices", "splits",
                "estimates", "earnings_calendar", "profile", "market_cap_history", "delisted_list")


@dataclass(frozen=True)
class DataSource:
    key: str
    name: str
    capabilities: tuple[str, ...]
    requires: tuple[str, ...] = ()
    point_in_time: str = ""
    notes: str = ""
    api: bool = True

    def configured(self) -> bool:
        return self.api and all(os.getenv(v) for v in self.requires)

    def missing(self) -> list[str]:
        return [v for v in self.requires if not os.getenv(v)]


REGISTRY: dict[str, DataSource] = {
    "sec_edgar": DataSource(
        "sec_edgar", "SEC EDGAR", ("filings", "fundamentals", "announcement_times", "shares_outstanding"),
        ("SEC_USER_AGENT",),
        "Yes – acceptance timestamps and every XBRL version with its filing time.",
        "Primary source. Free; 10 req/s fair-access limit."),
    "yahoo": DataSource(
        "yahoo", "Yahoo Finance (yfinance)", ("prices", "splits"), (),
        "Prices are as of their date; only currently listed tickers (survivorship).",
        "Default price source. Free, unofficial."),
    "fmp": DataSource(
        "fmp", "Financial Modeling Prep (CapEdge's market-data vendor)",
        ("estimates", "earnings_calendar", "profile", "market_cap_history", "prices", "splits", "delisted_list"),
        ("FMP_API_KEY",),
        "Partial – calendar snapshots are PIT from the day the system first stores them; historical consensus "
        "estimates and market caps are vendor-reconstructed and cannot be verified PIT.",
        "Free plan: 250 calls/day, ~5 years of history, limited coverage. Paid plans lift limits."),
    "capedge": DataSource(
        "capedge", "CapEdge", (), (), "n/a",
        "No public API. CapEdge's data comes from SEC EDGAR and Financial Modeling Prep, both integrated directly.",
        api=False),
}


def configured_sources() -> list[DataSource]:
    return [s for s in REGISTRY.values() if s.configured()]


def provider_for(capability: str, preferred: str | None = None) -> DataSource | None:
    if preferred and preferred in REGISTRY and REGISTRY[preferred].configured() \
            and capability in REGISTRY[preferred].capabilities:
        return REGISTRY[preferred]
    for s in REGISTRY.values():
        if capability in s.capabilities and s.configured():
            return s
    return None
