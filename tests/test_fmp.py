"""Financial Modeling Prep (CapEdge's data vendor) integration – no network.

HTTP is mocked with payloads shaped exactly like FMP's documented /stable responses.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from collectors.fmp_client import FMPAccessError, FMPBudgetExceeded, FMPClient
from collectors.fmp_collector import (FMPCollector, normalize_report_time, parse_earnings, parse_market_cap,
                                      parse_prices, parse_profile, parse_splits)
from core.database import connect, init_db, query_df, upsert_df
from core.vendor_data import apply_vendor_dates, calendar_projection, mcap_fallback

EARN = [{"symbol": "AAPL", "date": "2026-07-30", "epsActual": 1.91, "epsEstimated": 1.88, "revenueActual": 1.1e11,
         "revenueEstimated": 109038900000, "lastUpdated": "2026-07-30"}]
PROFILE = [{"symbol": "AAPL", "cik": "0000320193", "sector": "Technology", "industry": "Consumer Electronics",
            "isEtf": False, "isAdr": False, "isFund": False, "isActivelyTrading": True, "marketCap": 4.8e12, "price": 331.8}]


class FakeResp:
    def __init__(self, payload, status=200):
        self._p, self.status_code = payload, status
        import json
        self.content = json.dumps(payload).encode()
        self.text = self.content.decode()

    def json(self):
        return self._p


class FakeSession:
    def __init__(self, routes):
        self.routes, self.calls, self.headers = routes, [], {}

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, dict(params or {})))
        for k, v in self.routes.items():
            if url.endswith(k):
                return FakeResp(v(params) if callable(v) else v)
        return FakeResp({"Error Message": "Exclusive endpoint"})


@pytest.fixture()
def fmp_db(tmp_path):
    p = tmp_path / "fmp.duckdb"
    init_db(p)
    return p


# ---------------------------------------------------------------- parsers -----
def test_parse_documented_payloads():
    e = parse_earnings(EARN, date(2026, 7, 31))
    assert e.iloc[0]["eps_actual"] == 1.91 and e.iloc[0]["eps_estimated"] == 1.88
    assert e.iloc[0]["snapshot_date"] == date(2026, 7, 31)
    p = parse_profile(PROFILE)
    assert p["cik"] == 320193 and p["fmp_sector"] == "Technology" and p["fmp_is_etf"] is False
    m = parse_market_cap([{"symbol": "AAPL", "date": "2026-07-30", "marketCap": 4879177245542}])
    assert m.iloc[0]["market_cap"] == pytest.approx(4.879e12, rel=1e-3)
    sp = parse_splits([{"symbol": "AAPL", "date": "2020-08-31", "numerator": 4, "denominator": 1}], "AAPL")
    assert sp.iloc[0]["value"] == 4.0


def test_parse_prices_merges_dividend_adjusted_close():
    full = [{"symbol": "X", "date": "2026-07-29", "open": 10, "high": 11, "low": 9, "close": 10.5, "volume": 1000},
            {"symbol": "X", "date": "2026-07-30", "open": 10.5, "high": 11, "low": 10, "close": 10.8, "volume": 900}]
    adj = [{"symbol": "X", "date": "2026-07-29", "adjClose": 10.2}, {"symbol": "X", "date": "2026-07-30", "adjClose": 10.8}]
    df = parse_prices(full, adj, "X")
    assert list(df["adj_close"]) == [10.2, 10.8] and (df["source"] == "fmp").all()
    no_adj = parse_prices(full, None, "X")
    assert (no_adj["adj_close"] == no_adj["close"]).all() and (no_adj["source"] == "fmp_no_dividend_adj").all()


@pytest.mark.parametrize("raw,exp", [("bmo", "BMO"), ("amc", "AMC"), ("After Market Close", "AMC"), (None, None)])
def test_report_time_normalisation(raw, exp):
    assert normalize_report_time(raw) == exp


# ---------------------------------------------------------------- client -----
def test_error_message_raises_and_key_not_leaked(fmp_db, tmp_path):
    c = FMPClient("SECRET-KEY-123", tmp_path, fmp_db, session=FakeSession({}))
    with pytest.raises(FMPAccessError) as ei:
        c.get("earnings", {"symbol": "AAPL"})
    assert "SECRET-KEY-123" not in str(ei.value)


def test_daily_budget_enforced_and_counted(fmp_db, tmp_path):
    c = FMPClient("k", tmp_path, fmp_db, daily_budget=2, per_minute=6000, session=FakeSession({"/earnings": EARN}))
    c.get("earnings", {"symbol": "A"})
    c.get("earnings", {"symbol": "B"})
    with pytest.raises(FMPBudgetExceeded):
        c.get("earnings", {"symbol": "C"})
    assert query_df(fmp_db, "SELECT calls FROM api_usage WHERE source = 'fmp'")["calls"][0] == 2


def test_missing_key_refused(tmp_path):
    with pytest.raises(FMPAccessError):
        FMPClient("", tmp_path)


# ------------------------------------------------------ collector / resume -----
def test_enrichment_is_budgeted_and_resumable(fmp_db, tmp_path):
    with connect(fmp_db) as con:
        upsert_df(con, "companies", pd.DataFrame({"cik": [1, 2, 3], "ticker": ["AAA", "BBB", "CCC"],
                                                  "is_candidate": [True] * 3}), ["cik"])
    routes = {"/earnings": lambda p: [{**EARN[0], "symbol": p["symbol"]}],
              "/profile": lambda p: [{**PROFILE[0], "symbol": p["symbol"], "cik": None}],
              "/historical-market-capitalization": lambda p: [{"symbol": p["symbol"], "date": "2026-07-30", "marketCap": 1e8}]}
    comp = lambda: query_df(fmp_db, "SELECT cik, ticker, fmp_fetched_at FROM companies")  # noqa: E731
    c1 = FMPCollector(fmp_db, FMPClient("k", tmp_path, fmp_db, daily_budget=7, per_minute=6000, session=FakeSession(routes)))
    s1 = c1.enrich(comp())
    assert s1["done"] == 2 and s1["budget_exhausted"]  # 3 calls per company, budget 7
    with connect(fmp_db) as con:  # next day: fresh budget
        con.execute("DELETE FROM api_usage")
    s2 = FMPCollector(fmp_db, FMPClient("k", tmp_path, fmp_db, daily_budget=7, per_minute=6000,
                                        session=FakeSession(routes))).enrich(comp())
    assert s2["stale"] == 1 and s2["done"] == 1
    assert query_df(fmp_db, "SELECT COUNT(*) n FROM companies WHERE fmp_fetched_at IS NULL")["n"][0] == 0
    assert query_df(fmp_db, "SELECT COUNT(DISTINCT symbol) n FROM fmp_earnings")["n"][0] == 3
    assert query_df(fmp_db, "SELECT fmp_sector FROM companies WHERE cik = 1")["fmp_sector"][0] == "Technology"


# ------------------------------------------------------------ PIT rules -----
def _ev():
    return pd.DataFrame({"event_id": ["e1"], "ticker": ["AAA"], "day0": [pd.Timestamp("2024-05-01")],
                         "observable_date": [pd.Timestamp("2024-05-02")],
                         "projected_next_earnings": [pd.Timestamp("2024-07-31")]})


def test_calendar_snapshot_used_only_if_fetched_before_decision():
    from core.calendar import session_close_utc
    before = pd.DataFrame({"symbol": ["AAA"], "date": [pd.Timestamp("2024-07-25")], "snapshot_date": [date(2024, 5, 1)],
                           "fetched_at": [pd.Timestamp("2024-05-01 23:00")]})
    after = before.assign(fetched_at=pd.Timestamp("2024-05-03 01:00"))  # after the 2024-05-02 close
    used = calendar_projection(_ev(), before, session_close_utc).iloc[0]
    assert used["projected_next_earnings"] == pd.Timestamp("2024-07-25")
    assert used["projected_source"] == "fmp_calendar_snapshot"
    unused = calendar_projection(_ev(), after, session_close_utc).iloc[0]
    assert unused["projected_next_earnings"] == pd.Timestamp("2024-07-31")
    assert unused["projected_source"] == "own_history"


def test_vendor_date_override_uses_end_of_day_and_only_moves_earlier():
    ev = pd.DataFrame({"available_time_utc": [pd.Timestamp("2024-05-10 20:00"), pd.Timestamp("2024-05-10 20:00")],
                       "fmp_date": [pd.Timestamp("2024-05-07"), pd.Timestamp("2024-05-12")],
                       "fmp_date_diff_days": [-3, 2], "data_flags": [None, None]})
    out = apply_vendor_dates(ev)
    assert out.iloc[0]["available_time_utc"] == pd.Timestamp("2024-05-08 00:00")  # 20:00 EDT = 00:00 UTC
    assert "announce_date_from_fmp" in out.iloc[0]["data_flags"]
    assert out.iloc[1]["available_time_utc"] == pd.Timestamp("2024-05-10 20:00")


def test_mcap_fallback_only_fills_missing_and_uses_past_values():
    ev = pd.DataFrame({"event_id": ["a", "b"], "ticker": ["AAA", "AAA"], "decision_date": [pd.Timestamp("2024-05-02")] * 2,
                       "market_cap": [np.nan, 5e8], "mcap_source": ["missing", "pit"]})
    fm = pd.DataFrame({"symbol": ["AAA", "AAA"], "date": [pd.Timestamp("2024-05-01"), pd.Timestamp("2024-05-03")],
                       "market_cap": [3e8, 9e9]})
    out = mcap_fallback(ev, fm).set_index("event_id")
    assert out.loc["a", "market_cap"] == 3e8 and out.loc["a", "mcap_source"] == "fmp_historical"
    assert out.loc["b", "market_cap"] == 5e8 and out.loc["b", "mcap_source"] == "pit"


def test_future_calendar_snapshots_do_not_change_signals(demo_db_copy):
    """Injecting calendar snapshots fetched in the future must not alter any signal (no look-ahead)."""
    from config.settings import StrategyConfig
    from core.signals import build_signals
    cfg = StrategyConfig(min_window_obs=10)
    before = build_signals(demo_db_copy, cfg, use_cache=False).set_index("event_id")["projected_next_earnings"]
    ev = query_df(demo_db_copy, "SELECT ticker, available_time_utc FROM earnings_events")
    fake = pd.DataFrame({"snapshot_date": date(2099, 1, 1), "symbol": ev["ticker"],
                         "date": (pd.to_datetime(ev["available_time_utc"]) + pd.Timedelta(days=30)).dt.date,
                         "fetched_at": pd.Timestamp("2099-01-01")}).drop_duplicates(["symbol", "date"])
    with connect(demo_db_copy) as con:
        upsert_df(con, "fmp_earnings_calendar", fake, ["snapshot_date", "symbol", "date"])
    after = build_signals(demo_db_copy, cfg, use_cache=False).set_index("event_id")["projected_next_earnings"]
    pd.testing.assert_series_equal(before.sort_index(), after.sort_index())


def test_demo_fmp_data_flows_into_signals_and_features(demo_db):
    from ai_research.features import FeatureContext, compute_feature
    from config.settings import StrategyConfig
    from core.signals import build_signals
    s = build_signals(demo_db, StrategyConfig(min_window_obs=10), use_cache=False)
    assert s["fmp_eps_estimated"].notna().mean() > 0.5
    assert (s["projected_source"] == "fmp_calendar_snapshot").any()
    assert (s["sector_source_used"] == "fmp").mean() > 0.5
    f = compute_feature(FeatureContext(demo_db, s), "analyst_eps_surprise")
    assert f.notna().sum() > 100


def test_source_registry():
    from collectors.sources import REGISTRY
    assert REGISTRY["capedge"].api is False and not REGISTRY["capedge"].configured()
    assert "estimates" in REGISTRY["fmp"].capabilities and REGISTRY["fmp"].requires == ("FMP_API_KEY",)
