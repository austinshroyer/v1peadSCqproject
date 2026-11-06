"""Unit tests: announcement timing, entry/exit timing, costs, sizing, risk controls, metrics."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from backtesting.costs import estimate_cost
from backtesting.metrics import equity_metrics
from config.settings import StrategyConfig
from core.calendar import (TradingCalendar, classify_timing, first_tradable_session, nyse_holidays,
                           session_open_utc, signal_timeline)
from core.portfolio import size_entries
from core.risk import evaluate_risk

CAL = TradingCalendar.from_rules(date(2024, 1, 1), date(2025, 12, 31))


# ---------------------------------------------------------------- timing -----
@pytest.mark.parametrize("utc,expected", [
    ("2024-10-31T20:30:00Z", "AMC"),      # 16:30 EDT
    ("2024-10-31T12:00:00Z", "BMO"),      # 08:00 EDT
    ("2024-10-31T15:00:00Z", "DURING"),   # 11:00 EDT
    ("2024-11-02T15:00:00Z", "NON_SESSION"),  # Saturday
    ("2024-01-10T14:15:00Z", "BMO"),      # 09:15 EST (winter offset)
    ("2024-01-10T14:45:00Z", "DURING"),   # 09:45 EST
])
def test_classify_timing_dst_aware(utc, expected):
    assert classify_timing(utc, CAL) == expected


def test_amc_cannot_trade_same_day_open():
    s = first_tradable_session("2024-10-31T20:30:00Z", CAL)
    assert s == pd.Timestamp("2024-11-01")
    assert session_open_utc(s) > pd.Timestamp("2024-10-31 20:30")


def test_composite_entry_waits_for_ear_close_t_plus_1():
    tl = signal_timeline("2024-10-31T20:30:00Z", CAL, "composite")  # AMC Thursday
    assert tl["day0"] == pd.Timestamp("2024-10-31")
    assert tl["observable_date"] == pd.Timestamp("2024-11-01")  # EAR needs close of T+1
    assert tl["entry_date"] == pd.Timestamp("2024-11-04")       # next session (Monday)


def test_bmo_sue_only_conservative_vs_same_day():
    cons = signal_timeline("2024-10-31T11:00:00Z", CAL, "sue_only")
    assert cons["entry_date"] == pd.Timestamp("2024-11-01")
    same = signal_timeline("2024-10-31T11:00:00Z", CAL, "sue_only", bmo_same_day_entry=True)
    assert same["entry_date"] == pd.Timestamp("2024-10-31")
    assert session_open_utc(same["entry_date"]) > pd.Timestamp("2024-10-31 11:00")


def test_weekend_filing_day0_is_next_session():
    tl = signal_timeline("2024-11-02T15:00:00Z", CAL, "composite")
    assert tl["day0"] == pd.Timestamp("2024-11-04")
    assert tl["entry_date"] == pd.Timestamp("2024-11-06")


def test_holiday_rules():
    h = nyse_holidays(2024)
    assert date(2024, 3, 29) in h and date(2024, 7, 4) in h and date(2024, 11, 28) in h
    assert date(2024, 7, 5) not in h


def test_calendar_navigation():
    assert CAL.next_session("2024-12-24") == pd.Timestamp("2024-12-26")
    assert CAL.offset("2024-12-23", 2) == pd.Timestamp("2024-12-26")
    assert CAL.sessions_between("2024-12-23", "2024-12-27") == 3


# ---------------------------------------------------------------- costs -----
def test_cost_model_formula():
    c = estimate_cost(notional=50_000, price=10, cs_spread=0.02, vol_daily=0.03, adv=1_000_000, impact_k=1.0)
    half_spread = 0.5 * 0.02 * 1e4
    impact = 0.03 * np.sqrt(50_000 / 1_000_000) * 1e4
    assert c.total_bps == pytest.approx(half_spread + impact)
    assert c.total_dollars == pytest.approx(50_000 * (half_spread + impact) / 1e4)
    assert c.spread_source == "corwin_schultz"


def test_cost_missing_spread_uses_explicit_assumption_not_zero():
    c = estimate_cost(10_000, 10, float("nan"), 0.02, 1e6, default_spread_bps=60)
    assert c.spread_source == "assumed"
    assert c.spread_bps == pytest.approx(30.0)
    assert c.total_bps > 30


def test_cost_multiplier_scales_linearly():
    a = estimate_cost(10_000, 10, 0.01, 0.02, 1e6, multiplier=1.0)
    b = estimate_cost(10_000, 10, 0.01, 0.02, 1e6, multiplier=2.0)
    assert b.total_bps == pytest.approx(2 * a.total_bps)


# ---------------------------------------------------------------- sizing -----
def _cands(**kw):
    base = {"ticker": ["A", "B", "C"], "event_id": ["a", "b", "c"], "vol60": [0.02, 0.04, 0.02],
            "adv20": [1e8, 1e8, 1e8], "sector": ["Tech", "Tech", "Energy"], "composite": [3.0, 2.0, 1.0],
            "ref_vol": [0.02, 0.02, 0.02]}
    base.update(kw)
    return pd.DataFrame(base)


def test_inverse_vol_sizing_proportional():
    cfg = StrategyConfig(target_holdings=50, max_position_weight=0.5)
    s = {x.ticker: x for x in size_entries(_cands(), 1e6, 1e6, {}, 0, cfg)}
    assert s["A"].target_weight == pytest.approx(2 * s["B"].target_weight, rel=1e-6)


def test_position_cap_4pct():
    cfg = StrategyConfig(target_holdings=5)
    s = size_entries(_cands(), 1e6, 1e6, {}, 0, cfg)
    assert all(x.target_weight <= cfg.max_position_weight + 1e-12 for x in s)
    assert "max_position_weight" in s[0].binding


def test_adv_participation_cap():
    cfg = StrategyConfig()
    s = size_entries(_cands(adv20=[100_000, 1e8, 1e8]), 1e7, 1e7, {}, 0, cfg)
    a = [x for x in s if x.ticker == "A"][0]
    assert a.notional <= 0.05 * 100_000 + 1e-6 or a.notional == 0


def test_sector_cap():
    cfg = StrategyConfig(max_sector_weight=0.25)
    s = size_entries(_cands(), 1e6, 1e6, {"Tech": 0.24}, 0, cfg)
    tech = sum(x.target_weight for x in s if x.ticker in ("A", "B"))
    assert tech <= 0.01 + 1e-9


def test_max_holdings_and_cash_constraint():
    cfg = StrategyConfig(max_holdings=2)
    s = size_entries(_cands(), 1e6, 1e6, {}, 1, cfg)
    assert len(s) == 1
    s2 = size_entries(_cands(), 1e6, 5_000, {}, 0, cfg.replace(max_holdings=40))
    assert sum(x.notional for x in s2) <= 5_000


# ---------------------------------------------------------------- risk -----
def test_drawdown_triggers_and_hysteresis():
    cfg = StrategyConfig()
    st, ev = evaluate_risk([100, 87], 100, cfg, "2024-01-02")
    assert st.status == "REDUCED" and st.size_mult == 0.5 and st.allow_entries
    st2, _ = evaluate_risk([100, 79], 100, cfg, "2024-01-03", st.status)
    assert st2.status == "NO_NEW_ENTRIES" and not st2.allow_entries
    st3, _ = evaluate_risk([100, 89], 100, cfg, "2024-01-04", "REDUCED")  # 11% < 12% but within buffer
    assert st3.status == "REDUCED"
    st4, ev4 = evaluate_risk([100, 91], 100, cfg, "2024-01-05", "REDUCED")
    assert st4.status == "NORMAL" and ev4 and ev4[0].trigger == "recovered"


def test_reconciliation_mismatch_halts():
    st, ev = evaluate_risk([100], 100, StrategyConfig(), "2024-01-02", reconciliation_ok=False)
    assert st.status == "HALTED" and not st.allow_entries


def test_sharpe_floor_pause():
    cfg = StrategyConfig()
    rng = np.random.default_rng(0)
    eq = list(100 * np.cumprod(1 + rng.normal(-0.002, 0.01, 200)))
    st, _ = evaluate_risk(eq, max(eq), cfg.replace(dd_stop_threshold=0.99, dd_reduce_threshold=0.98), "2024-06-01",
                          sharpe_floor=0.0)
    assert st.status == "PAUSED"


def test_drawdown_metric():
    eq = pd.Series([100, 120, 90, 110], index=pd.bdate_range("2024-01-01", periods=4))
    assert equity_metrics(eq)["max_drawdown"] == pytest.approx(90 / 120 - 1)


def test_partial_intraday_bar_is_dropped():
    from collectors.price_collector import drop_incomplete_session
    df = pd.DataFrame({"date": [date(2024, 3, 4), date(2024, 3, 5)], "close": [1.0, 2.0]})
    during = drop_incomplete_session(df, pd.Timestamp("2024-03-05 17:00", tz="UTC"))  # 12:00 ET
    after = drop_incomplete_session(df, pd.Timestamp("2024-03-05 22:00", tz="UTC"))   # 17:00 ET
    assert len(during) == 1 and len(after) == 2
