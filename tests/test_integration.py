"""Integration tests on the synthetic database: point-in-time integrity, leakage, accounting,
idempotency, backtest/paper consistency, walk-forward separation, research ledger."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ai_research.experiment_ledger import load_ledger, record_experiment, verify_chain
from ai_research.hypotheses import PromotionError, list_hypotheses, seed_registry, transition
from backtesting.engine import BacktestEngine
from backtesting.validation import walk_forward
from core.calendar import session_open_utc
from core.database import connect, query_df, upsert_df
from core.signals import build_signals, compute_event_base, load_calendar, standardize
from paper_trading.engine import PaperTradingEngine
from paper_trading.reconciliation import reconcile
from pipeline.ingest import rebuild_earnings_events


@pytest.fixture(scope="module")
def sig(demo_db):
    from config.settings import StrategyConfig
    return build_signals(demo_db, StrategyConfig(min_window_obs=10, entry_percentile=0.8), use_cache=False)


# ---------------------------------------------------- point in time -----
def test_entries_open_after_information_is_public(sig):
    s = sig[sig["entry_date"].notna()]
    opens = s["entry_date"].map(session_open_utc)
    assert (opens > pd.to_datetime(s["available_time_utc"])).all()


def test_composite_entry_after_ear_window(sig):
    s = sig[sig["entry_date"].notna()]
    assert (pd.to_datetime(s["entry_date"]) > pd.to_datetime(s["d_p1"])).all()
    assert (pd.to_datetime(s["observable_date"]) >= pd.to_datetime(s["d_p1"])).all()


def test_ear_matches_manual_computation(demo_db, sig):
    s = sig.dropna(subset=["ear"]).sample(25, random_state=3)
    px = query_df(demo_db, "SELECT ticker, date, ret FROM price_features")
    px["date"] = pd.to_datetime(px["date"])
    b = query_df(demo_db, "SELECT date, adj_close FROM benchmark_prices ORDER BY date")
    b["date"] = pd.to_datetime(b["date"])
    b = b.set_index("date")["adj_close"].pct_change()
    pxi = px.set_index(["ticker", "date"])["ret"]
    for r in s.itertuples():
        manual = sum(pxi[(r.ticker, pd.Timestamp(d))] - b[pd.Timestamp(d)] for d in (r.d_m1, r.day0, r.d_p1))
        assert r.ear == pytest.approx(manual, abs=1e-10)


def test_sue_history_uses_only_versions_public_before_announcement(demo_db_copy):
    """Inject an absurd restatement filed AFTER every announcement: SUE values must not change."""
    from config.settings import StrategyConfig
    cfg = StrategyConfig(min_window_obs=10)
    before = compute_event_base(demo_db_copy, cfg).set_index("event_id")["sue_raw"]
    with connect(demo_db_copy) as con:
        q = con.execute("SELECT * FROM quarterly_financials WHERE metric = 'eps_diluted'").df()
        q["accession"] = q["accession"] + "-FUTURE"
        q["value"] = q["value"] + 99.0
        q["available_time"] = pd.Timestamp("2099-01-01")
        q["filed_date"] = pd.Timestamp("2099-01-01").date()
        upsert_df(con, "quarterly_financials", q, ["cik", "metric", "period_end", "accession"])
    after = compute_event_base(demo_db_copy, cfg).set_index("event_id")["sue_raw"]
    pd.testing.assert_series_equal(before.sort_index(), after.sort_index())


def test_standardisation_has_no_future_leakage(demo_db):
    """Signals for events observable before a cutoff are identical whether or not later events exist."""
    from config.settings import StrategyConfig
    cfg = StrategyConfig(min_window_obs=10)
    base = compute_event_base(demo_db, cfg)
    full = standardize(base, cfg).set_index("event_id")
    cutoff = pd.Timestamp("2018-06-30")
    trunc = standardize(base[base["observable_date"] <= cutoff].copy(), cfg).set_index("event_id")
    common = trunc.index
    for c in ("sue", "z_sue", "z_ear", "composite", "rank_pct"):
        pd.testing.assert_series_equal(full.loc[common, c], trunc.loc[common, c], check_names=False)


def test_backtest_is_causal(demo_db, cfg):
    """Extending the end date must not change any earlier equity value."""
    cal = load_calendar(demo_db)
    sig = build_signals(demo_db, cfg, cal)
    a = BacktestEngine(demo_db, cfg, sig, cal).run("2016-01-01", "2018-12-31", persist=False)
    b = BacktestEngine(demo_db, cfg, sig, cal).run("2016-01-01", "2020-12-31", persist=False)
    upto = a.equity.index[-2]  # last day of `a` is the forced liquidation
    pd.testing.assert_series_equal(a.equity["equity"].loc[:upto], b.equity["equity"].loc[:upto])
    assert len(a.trades) > 5


# ---------------------------------------------------------- accounting -----
def test_backtest_accounting_identity(demo_db, cfg):
    r = BacktestEngine(demo_db, cfg).run("2016-01-01", "2020-12-31", persist=False)
    e, t = r.equity, r.trades
    assert np.allclose(e["equity"].iloc[:-1], (e["cash"] + e["positions_value"]).iloc[:-1])
    # final equity = initial + Σ net trade P&L (everything liquidated at the end)
    assert e["equity"].iloc[-1] == pytest.approx(cfg.initial_capital + t["net_pnl"].sum(), rel=1e-9)
    assert (e["cash"] >= -1e-6).all()
    assert (t["entry_notional"] / cfg.initial_capital).max() < cfg.max_position_weight * 1.6
    assert r.equity["n_positions"].max() <= cfg.max_holdings
    assert set(t["exit_reason"]) <= {"holding_period", "pre_earnings", "new_earnings_observed", "data_ended",
                                     "end_of_backtest", "stop_loss"}
    assert t["holding_days"].max() <= cfg.holding_days


def test_cost_stress_monotone(demo_db, cfg):
    cal = load_calendar(demo_db)
    sig = build_signals(demo_db, cfg, cal)
    r1 = BacktestEngine(demo_db, cfg, sig, cal).run("2016-01-01", "2019-12-31", persist=False)
    r2 = BacktestEngine(demo_db, cfg.replace(cost_multiplier=2.0), sig, cal).run("2016-01-01", "2019-12-31", persist=False)
    assert r2.metrics["total_costs"] > r1.metrics["total_costs"]


# ---------------------------------------------------------- duplicates -----
def test_upsert_and_event_rebuild_idempotent(demo_db_copy):
    n0 = query_df(demo_db_copy, "SELECT COUNT(*) n FROM earnings_events")["n"][0]
    rebuild_earnings_events(demo_db_copy)
    rebuild_earnings_events(demo_db_copy)
    n1 = query_df(demo_db_copy, "SELECT COUNT(*) n FROM earnings_events")["n"][0]
    assert n0 == n1
    px = query_df(demo_db_copy, "SELECT * FROM daily_prices LIMIT 500")
    with connect(demo_db_copy) as con:
        upsert_df(con, "daily_prices", pd.concat([px, px]), ["ticker", "date"])
    d = query_df(demo_db_copy, "SELECT COUNT(*) n FROM (SELECT ticker, date, COUNT(*) c FROM daily_prices "
                               "GROUP BY 1, 2 HAVING c > 1)")["n"][0]
    assert d == 0


# ---------------------------------------------------------- paper -----
def test_paper_trading_idempotent_and_reconciles(demo_db_copy, cfg):
    eng = PaperTradingEngine(demo_db_copy, "t1")
    eng.create_account(cfg, "2019-01-02")
    r1 = eng.run(until="2019-12-31")
    fills1 = query_df(demo_db_copy, "SELECT COUNT(*) n FROM paper_trading_fills WHERE account_id = 't1'")["n"][0]
    r2 = eng.run(until="2019-12-31")  # same window again → nothing new
    fills2 = query_df(demo_db_copy, "SELECT COUNT(*) n FROM paper_trading_fills WHERE account_id = 't1'")["n"][0]
    assert r1["sessions_processed"] > 200 and r2["sessions_processed"] == 0
    assert fills1 == fills2 > 0
    assert reconcile(demo_db_copy, "t1")["ok"]


def test_paper_matches_backtest(demo_db_copy, cfg):
    """Same config + same sessions → identical trades in paper trading and the backtester."""
    cal = load_calendar(demo_db_copy)
    start = pd.Timestamp("2018-01-02")
    eng = PaperTradingEngine(demo_db_copy, "cmp")
    eng.create_account(cfg, cal.prev_session(start))
    eng.run(until="2019-06-28")
    bt = BacktestEngine(demo_db_copy, cfg).run(start, "2019-06-28", persist=False)
    paper = query_df(demo_db_copy, "SELECT * FROM paper_closed_trades WHERE account_id = 'cmp'")
    btt = bt.trades[bt.trades["exit_reason"] != "end_of_backtest"]
    assert len(paper) == len(btt) > 0
    p = paper.sort_values("trade_id").reset_index(drop=True)
    b = btt.sort_values("trade_id").reset_index(drop=True)
    assert list(p["trade_id"]) == list(b["trade_id"])
    np.testing.assert_allclose(p["net_pnl"], b["net_pnl"], rtol=1e-9)


def test_reconciliation_mismatch_halts_paper(demo_db_copy, cfg):
    eng = PaperTradingEngine(demo_db_copy, "t2")
    eng.create_account(cfg, "2019-01-02")
    eng.run(until="2019-06-28")
    with connect(demo_db_copy) as con:
        con.execute("UPDATE paper_accounts SET cash = cash + 1000 WHERE account_id = 't2'")
    res = eng.run()
    assert res["status"] == "HALTED"
    assert eng.account()["status"] == "HALTED"


# ---------------------------------------------------------- validation -----
def test_walk_forward_separation(demo_db, cfg):
    wf = walk_forward(demo_db, cfg, train_years=2, grid={"entry_percentile": [0.8], "sue_weight": [0.5]},
                      start_year=2019, end_year=2020)
    cal = load_calendar(demo_db)
    for f in wf.folds.itertuples():
        assert pd.Timestamp(f.train_end) < pd.Timestamp(f.test_start)
        assert cal.sessions_between(f.train_end, f.test_start) >= cfg.holding_days + 5
        assert pd.Timestamp(f.test_start).year == f.test_year
    assert wf.oos_equity.index.is_monotonic_increasing


def test_ledger_append_only_and_tamper_evident(demo_db_copy):
    for i in range(3):
        record_experiment(demo_db_copy, None, "backtest", "f", {"i": i}, {"sharpe": 0.1 * i})
    ok, _ = verify_chain(demo_db_copy)
    assert ok and len(load_ledger(demo_db_copy)) == 3
    with connect(demo_db_copy) as con:
        con.execute("UPDATE experiment_ledger SET results_json = '{\"sharpe\": 9}' WHERE params_json LIKE '%\"i\": 1%'")
    ok2, bad = verify_chain(demo_db_copy)
    assert not ok2 and bad == 1


def test_promotion_requires_human_approval(demo_db_copy):
    seed_registry(demo_db_copy)
    h = list_hypotheses(demo_db_copy).iloc[0]
    hid = h["hypothesis_id"]
    transition(demo_db_copy, hid, "testing", "system")
    with pytest.raises(PromotionError):
        transition(demo_db_copy, hid, "paper_trading", "llm", approver="llm")  # not passed + no human
    transition(demo_db_copy, hid, "passed_validation", "system")
    with pytest.raises(PromotionError):
        transition(demo_db_copy, hid, "paper_trading", "system", approver="")
    transition(demo_db_copy, hid, "paper_trading", "user", approver="Jane Analyst")
    assert list_hypotheses(demo_db_copy).set_index("hypothesis_id").loc[hid, "approved_by"] == "Jane Analyst"


def test_unimplementable_features_not_fabricated(demo_db_copy):
    from ai_research.features import FEATURES, FeatureContext, compute_feature
    assert not FEATURES["sue_x_institutional"].implementable
    assert not FEATURES["short_interest_change"].implementable
    with pytest.raises(ValueError):
        compute_feature(FeatureContext(demo_db_copy, pd.DataFrame()), "short_interest_change")


def test_write_waits_for_same_process_read_only_connection(tmp_path):
    """A read-write open while this process holds a read-only connection must wait, not fail
    (the Stochastic Discovery live panel polls read-only while page loads write)."""
    import threading
    import time
    p = tmp_path / "race.duckdb"
    with connect(p) as c:
        c.execute("CREATE TABLE t (x INTEGER)")
    opened = threading.Event()

    def hold():
        with connect(p, read_only=True):
            opened.set()
            time.sleep(0.8)

    th = threading.Thread(target=hold)
    th.start()
    opened.wait(5)
    with connect(p) as c:
        c.execute("INSERT INTO t VALUES (1)")
    th.join()
    with connect(p, read_only=True) as c:
        assert c.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 1
