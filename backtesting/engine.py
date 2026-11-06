"""Chronological event-driven backtest engine.

The engine is intentionally thin: it builds the signal table once, loads the
market panel, and calls the *shared* ``core.simulation.process_session`` for
each session in order. All trading logic lives in ``core.simulation`` and is
reused verbatim by paper trading.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from backtesting.metrics import annual_returns, bucket_performance, full_report
from config.settings import StrategyConfig
from core.calendar import TradingCalendar
from core.database import connect, get_meta, insert_df, upsert_df
from core.logging_utils import get_logger
from core.market import MarketPanel
from core.signals import build_signals, load_calendar
from core.simulation import PEADStrategy, PortfolioState, process_session

log = get_logger(__name__)


@dataclass
class BacktestResult:
    run_id: str
    name: str
    cfg: StrategyConfig
    start: pd.Timestamp
    end: pd.Timestamp
    equity: pd.DataFrame
    trades: pd.DataFrame
    risk_events: pd.DataFrame
    metrics: dict
    annual: pd.DataFrame
    buckets: pd.DataFrame
    data_mode: str
    caveats: list[str] = field(default_factory=list)
    signals_used: int = 0
    duration_sec: float = 0.0


def data_caveats(db_path: Path, signals: pd.DataFrame | None = None) -> tuple[str, list[str]]:
    with connect(db_path, read_only=True) as con:
        mode = get_meta(con, "data_mode", "REAL") or "REAL"
    cav: list[str] = []
    if mode.startswith("DEMO"):
        cav.append("SYNTHETIC DEMO DATA: the data-generating process contains an injected drift. Results demonstrate "
                   "the machinery only and are NOT evidence about real markets.")
    else:
        cav.append("SURVIVORSHIP BIAS: the free price source only covers currently listed tickers; companies that "
                   "delisted before data collection are missing. Treat results as optimistic.")
        cav.append("Security-type classification (ADR/SPAC/fund) uses current SEC metadata, not point-in-time.")
    if signals is not None and not signals.empty and "mcap_source" in signals:
        approx = (signals["mcap_source"] == "approx_future_shares") & signals["in_universe"]
        if approx.any():
            cav.append(f"{int(approx.sum())} qualifying events used a later-reported share count for market cap "
                       "(approximate universe mode).")
        if "mcap_source" in signals:
            n = int(((signals["mcap_source"] == "fmp_historical") & signals["in_universe"]).sum())
            if n:
                cav.append(f"{n} qualifying events used FMP historical market cap (vendor-reconstructed, approximate).")
        if "projected_source" in signals:
            n = int((signals["projected_source"] == "fmp_calendar_snapshot").sum())
            if n:
                cav.append(f"{n} events scheduled their pre-earnings exit from FMP forward-calendar snapshots taken "
                           "before the decision (point-in-time).")
        if "data_flags" in signals and signals["data_flags"].fillna("").str.contains("announce_date_from_fmp").any():
            cav.append("Some announcement times were moved earlier using FMP vendor dates (opt-in setting).")
        if "data_flags" in signals:
            n = signals["data_flags"].fillna("").str.contains("eps_from_periodic_report").sum()
            if n:
                cav.append(f"{n} events take EPS from the subsequent 10-Q/10-K XBRL (press releases are not "
                           "XBRL-tagged); assumes announced EPS = first-filed EPS.")
    return mode, cav


class BacktestEngine:
    def __init__(self, db_path: Path, cfg: StrategyConfig, signals: pd.DataFrame | None = None,
                 cal: TradingCalendar | None = None) -> None:
        errs = cfg.validate()
        if errs:
            raise ValueError("; ".join(errs))
        self.db_path = Path(db_path)
        self.cfg = cfg
        self.cal = cal or load_calendar(self.db_path, cfg.ear_benchmark)
        self.signals = signals if signals is not None else build_signals(self.db_path, cfg, self.cal)

    def run(self, start=None, end=None, name: str | None = None, persist: bool = True, kind: str = "backtest",
            experiment_id: str | None = None, parent_run_id: str | None = None, progress_cb=None) -> BacktestResult:
        t0 = time.time()
        cfg = self.cfg
        hist = self.cal.sessions[: self.cal.n_historical]
        start = pd.Timestamp(start) if start is not None else hist[0]
        end = pd.Timestamp(end) if end is not None else hist[-1]
        sessions = hist[(hist >= start) & (hist <= end)]
        if len(sessions) < 2:
            raise ValueError("Backtest window contains fewer than two trading sessions.")
        sig = self.signals
        sel = sig[sig["selected"].fillna(False).astype(bool)] if not sig.empty else sig
        sel = sel[(sel["entry_date"] >= sessions[0]) & (sel["entry_date"] <= sessions[-1])] if not sel.empty else sel
        tickers = sorted(sel["ticker"].unique()) if not sel.empty else []
        market = MarketPanel.load(self.db_path, tickers, sessions[0] - pd.Timedelta(days=10), sessions[-1],
                                  cfg.ear_benchmark)
        strategy = PEADStrategy(cfg, sig, self.cal)
        state = PortfolioState(cash=cfg.initial_capital, initial_capital=cfg.initial_capital,
                               peak_equity=cfg.initial_capital)
        rows, trades, revents = [], [], []
        n = len(sessions)
        for k, d in enumerate(sessions):
            last = k == n - 1
            res = process_session(state, d, market, strategy, cfg, self.cal, decide=not last)
            rows.append(res.equity_row)
            trades.extend(res.closed)
            for e in res.risk_events:
                revents.append({"date": e.date, "trigger": e.trigger, "action": e.action, "severity": e.severity,
                                "value": e.value, "threshold": e.threshold, "explanation": e.explanation})
            if progress_cb and k % 50 == 0:
                progress_cb(k / n)
        # liquidate at the final close so every trade is realised (flagged)
        d = sessions[-1]
        for t, p in list(state.positions.items()):
            b = market.bar(t, d)
            if b is None:
                continue
            from core.simulation import Order, _close_position, _new_id, simulate_fill
            o = Order(_new_id("O"), d, d, t, "SELL", "MOC", units=p.units, reason="end_of_backtest")
            f = simulate_fill(o, b, market, cfg, p)
            if f is not None:
                rec = _close_position(state, p, f, "end_of_backtest", market)
                rec["holding_days"] = self.cal.sessions_between(p.entry_date, d)
                trades.append(rec)
        if rows:
            rows[-1]["equity"] = state.equity()
            rows[-1]["gross_equity"] = state.equity() + state.cum_costs
            rows[-1]["cash"] = state.cash
            rows[-1]["positions_value"] = 0.0
            rows[-1]["n_positions"] = 0
        eq = pd.DataFrame(rows).set_index("date")
        tr = pd.DataFrame(trades)
        rev = pd.DataFrame(revents)
        metrics = full_report(eq, tr, cfg.risk_free_rate)
        metrics["n_signals_selected"] = int(len(sel))
        ann = annual_returns(eq["equity"], eq["benchmark"])
        buckets = bucket_performance(tr)
        mode, cav = data_caveats(self.db_path, sig)
        run_id = f"bt_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
        res = BacktestResult(run_id, name or f"{cfg.signal_mode} {start.date()}→{end.date()}", cfg, sessions[0],
                             sessions[-1], eq, tr, rev, metrics, ann, buckets, mode, cav, int(len(sel)),
                             time.time() - t0)
        if persist:
            save_result(self.db_path, res, kind, experiment_id, parent_run_id)
        log.info("backtest %s done in %.1fs: CAGR %.2f%% Sharpe %.2f trades %d", run_id, res.duration_sec,
                 100 * metrics.get("cagr", float("nan")), metrics.get("sharpe", float("nan")), metrics.get("n_trades", 0))
        return res


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (float, np.floating)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def save_result(db_path: Path, res: BacktestResult, kind: str = "backtest", experiment_id: str | None = None,
                parent_run_id: str | None = None) -> None:
    with connect(db_path) as con:
        con.execute("""INSERT INTO backtest_runs (run_id, name, created_at, kind, start_date, end_date, config_json,
                       config_hash, metrics_json, data_mode, data_caveats, parent_run_id, experiment_id, status, duration_sec)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    [res.run_id, res.name, datetime.now(timezone.utc).replace(tzinfo=None), kind, res.start.date(),
                     res.end.date(), res.cfg.to_json(), res.cfg.config_hash(), json.dumps(_clean(res.metrics)),
                     res.data_mode, json.dumps(res.caveats), parent_run_id, experiment_id, "complete", res.duration_sec])
        eq = res.equity.reset_index()
        eq["run_id"] = res.run_id
        insert_df(con, "backtest_equity", eq)
        if not res.trades.empty:
            tr = res.trades.copy()
            tr["run_id"] = res.run_id
            insert_df(con, "backtest_trades", tr)


def load_run(db_path: Path, run_id: str) -> dict:
    with connect(db_path, read_only=True) as con:
        run = con.execute("SELECT * FROM backtest_runs WHERE run_id = ?", [run_id]).df()
        eq = con.execute("SELECT * FROM backtest_equity WHERE run_id = ? ORDER BY date", [run_id]).df()
        tr = con.execute("SELECT * FROM backtest_trades WHERE run_id = ? ORDER BY entry_date", [run_id]).df()
    if run.empty:
        return {}
    r = run.iloc[0].to_dict()
    r["metrics"] = json.loads(r["metrics_json"]) if r.get("metrics_json") else {}
    r["config"] = json.loads(r["config_json"]) if r.get("config_json") else {}
    r["caveats"] = json.loads(r["data_caveats"]) if r.get("data_caveats") else []
    eq["date"] = pd.to_datetime(eq["date"])
    r["equity"] = eq.set_index("date")
    r["trades"] = tr
    return r


def list_runs(db_path: Path, kind: str | None = None) -> pd.DataFrame:
    sql = "SELECT run_id, name, kind, created_at, start_date, end_date, metrics_json, data_mode, config_hash FROM backtest_runs"
    params = []
    if kind:
        sql += " WHERE kind = ?"
        params.append(kind)
    sql += " ORDER BY created_at DESC"
    with connect(db_path, read_only=True) as con:
        df = con.execute(sql, params).df()
    if df.empty:
        return df
    m = df["metrics_json"].apply(lambda s: json.loads(s) if s else {})
    for k in ("cagr", "sharpe", "max_drawdown", "n_trades", "total_return", "excess_cagr"):
        df[k] = m.apply(lambda d: d.get(k))
    return df.drop(columns=["metrics_json"])
