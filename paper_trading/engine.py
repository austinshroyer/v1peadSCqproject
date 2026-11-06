"""Internal paper-trading engine (simulated fills only – no broker connection).

Each run:
  1. reconciles the persisted account against its fill ledger (mismatch → HALT)
  2. rebuilds the PEAD signal table from the latest data (same code as backtests)
  3. for every trading session after ``last_processed_date`` (catch-up after
     missed runs), calls the shared ``core.simulation.process_session``
  4. persists orders, fills, positions, cash, equity, risk metrics and risk
     events for that session in ONE transaction, then advances
     ``last_processed_date``

Because sessions are processed exactly once and each is committed atomically,
re-running the job (cron firing twice, a crash mid-run) cannot create
duplicate orders or fills.

ALL FILLS ARE SIMULATED. Nothing here talks to a brokerage.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import StrategyConfig
from core.database import connect, insert_df, upsert_df
from core.logging_utils import get_logger
from core.market import MarketPanel
from core.risk import RiskState, portfolio_risk_snapshot, sharpe_floor_from_backtest
from core.signals import build_signals, load_calendar
from core.simulation import Order, PEADStrategy, PortfolioState, Position, process_session
from paper_trading.orders import order_rows, load_pending_orders
from paper_trading.reconciliation import reconcile

log = get_logger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class PaperTradingEngine:
    def __init__(self, db_path: Path, account_id: str = "default") -> None:
        self.db_path = Path(db_path)
        self.account_id = account_id

    # ---- account lifecycle ----------------------------------------------
    def account(self) -> dict | None:
        with connect(self.db_path, read_only=True) as con:
            df = con.execute("SELECT * FROM paper_accounts WHERE account_id = ?", [self.account_id]).df()
        return None if df.empty else df.iloc[0].to_dict()

    def create_account(self, cfg: StrategyConfig, start_date=None, reference_run_id: str | None = None) -> dict:
        cal = load_calendar(self.db_path, cfg.ear_benchmark)
        last = cal.sessions[cal.n_historical - 1]
        start = pd.Timestamp(start_date) if start_date is not None else last
        start = cal.session(cal.index_on_or_before(start)) or last
        with connect(self.db_path) as con:
            con.execute("DELETE FROM paper_accounts WHERE account_id = ?", [self.account_id])
            con.execute("""INSERT INTO paper_accounts (account_id, created_at, initial_capital, cash, status,
                           last_processed_date, start_date, config_json, reference_run_id, peak_equity, cum_costs,
                           realized_pnl, risk_status, halt_reason, updated_at)
                           VALUES (?, ?, ?, ?, 'RUNNING', ?, ?, ?, ?, ?, 0, 0, 'NORMAL', NULL, ?)""",
                        [self.account_id, _now(), cfg.initial_capital, cfg.initial_capital, start.date(), start.date(),
                         cfg.to_json(), reference_run_id, cfg.initial_capital, _now()])
            con.execute("INSERT OR REPLACE INTO paper_equity VALUES (?, ?, ?, ?, 0, 0, ?, 0, 'NORMAL')",
                        [self.account_id, start.date(), cfg.initial_capital, cfg.initial_capital,
                         None])
        log.info("paper account %s created, start %s", self.account_id, start.date())
        return self.account()

    def reset(self, cfg: StrategyConfig | None = None, start_date=None) -> dict:
        acct = self.account()
        cfg = cfg or (StrategyConfig.from_dict(json.loads(acct["config_json"])) if acct else StrategyConfig())
        with connect(self.db_path) as con:
            for t in ("portfolio_positions", "paper_trading_orders", "paper_trading_fills", "paper_equity",
                      "paper_closed_trades"):
                con.execute(f"DELETE FROM {t} WHERE account_id = ?", [self.account_id])
            con.execute("DELETE FROM risk_metrics WHERE scope = ?", [f"paper:{self.account_id}"])
            con.execute("DELETE FROM risk_events WHERE scope = ?", [f"paper:{self.account_id}"])
        return self.create_account(cfg, start_date, acct.get("reference_run_id") if acct else None)

    def set_status(self, status: str, reason: str | None = None) -> None:
        assert status in ("RUNNING", "PAUSED", "HALTED")
        with connect(self.db_path) as con:
            con.execute("UPDATE paper_accounts SET status = ?, halt_reason = ?, updated_at = ? WHERE account_id = ?",
                        [status, reason, _now(), self.account_id])
            con.execute("INSERT INTO risk_events VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, ?, FALSE)",
                        [_now(), f"paper:{self.account_id}", _now().date(), "manual_control", status, "info",
                         f"Paper account set to {status} by user" + (f": {reason}" if reason else "")])

    # ---- state ------------------------------------------------------------
    def load_state(self, cfg: StrategyConfig) -> PortfolioState:
        acct = self.account()
        with connect(self.db_path, read_only=True) as con:
            pos = con.execute("SELECT * FROM portfolio_positions WHERE account_id = ?", [self.account_id]).df()
            eq = con.execute("SELECT date, equity FROM paper_equity WHERE account_id = ? ORDER BY date",
                             [self.account_id]).df()
            ev = con.execute("SELECT DISTINCT event_id FROM paper_trading_orders WHERE account_id = ? AND side = 'BUY' "
                             "AND status = 'FILLED'", [self.account_id]).df()
        st = PortfolioState(cash=float(acct["cash"]), initial_capital=float(acct["initial_capital"]),
                            peak_equity=float(acct["peak_equity"] or acct["initial_capital"]),
                            cum_costs=float(acct["cum_costs"] or 0), realized_pnl=float(acct["realized_pnl"] or 0))
        st.risk = RiskState(status=acct.get("risk_status") or "NORMAL")
        for r in pos.itertuples():
            st.positions[r.ticker] = Position(
                ticker=r.ticker, event_id=r.event_id, units=float(r.units), shares=float(r.shares or 0),
                entry_date=pd.Timestamp(r.entry_date), entry_price=float(r.entry_price),
                entry_adj_price=float(r.entry_adj_price), entry_notional=float(r.entry_notional),
                entry_cost=float(r.entry_cost), planned_exit_date=pd.Timestamp(r.planned_exit_date),
                sector=r.sector, market_cap=float(r.market_cap) if pd.notna(r.market_cap) else float("nan"),
                target_weight=float(r.target_weight or 0), signal=json.loads(r.signal_json or "{}"),
                last_adj_price=float(r.last_adj_price) if pd.notna(r.last_adj_price) else float("nan"),
                last_price=float(r.last_price) if pd.notna(r.last_price) else float("nan"),
                last_date=pd.Timestamp(r.last_date) if pd.notna(r.last_date) else None,
                bench_at_entry=float(r.signal_json and json.loads(r.signal_json).get("_bench_at_entry") or np.nan))
        st.pending = load_pending_orders(self.db_path, self.account_id)
        st.equity_history = eq["equity"].astype(float).tolist()
        st.equity_dates = [pd.Timestamp(d) for d in eq["date"]]
        st.traded_events = set(ev["event_id"].dropna())
        return st

    # ---- daily run --------------------------------------------------------
    def run(self, until=None, progress_cb=None) -> dict:
        acct = self.account()
        if acct is None:
            raise RuntimeError("No paper account – create one first.")
        if acct["status"] == "PAUSED":
            return {"status": "PAUSED", "sessions_processed": 0, "message": "Account paused by user."}
        cfg = StrategyConfig.from_dict(json.loads(acct["config_json"]))
        rec = reconcile(self.db_path, self.account_id)
        if not rec["ok"]:
            self.set_status("HALTED", "reconciliation mismatch: " + "; ".join(rec["issues"][:3]))
            return {"status": "HALTED", "sessions_processed": 0, "reconciliation": rec}
        if acct["status"] == "HALTED":
            return {"status": "HALTED", "sessions_processed": 0, "message": acct.get("halt_reason")}
        cal = load_calendar(self.db_path, cfg.ear_benchmark)
        hist = cal.sessions[: cal.n_historical]
        last_done = pd.Timestamp(acct["last_processed_date"])
        until = pd.Timestamp(until) if until is not None else hist[-1]
        todo = hist[(hist > last_done) & (hist <= until)]
        if len(todo) == 0:
            return {"status": acct["status"], "sessions_processed": 0, "message": "Up to date – no new sessions."}
        signals = build_signals(self.db_path, cfg, cal, persist=True)
        state = self.load_state(cfg)
        sel = signals[signals["selected"].fillna(False)] if not signals.empty else signals
        tickers = set(state.positions) | {o.ticker for o in state.pending}
        if not sel.empty:
            tickers |= set(sel[sel["entry_date"] >= last_done - pd.Timedelta(days=10)]["ticker"])
        start_panel = min([last_done] + [p.entry_date for p in state.positions.values()]) - pd.Timedelta(days=120)
        market = MarketPanel.load(self.db_path, sorted(tickers), start_panel, todo[-1], cfg.ear_benchmark)
        strategy = PEADStrategy(cfg, signals, cal)
        floor = self._sharpe_floor(acct.get("reference_run_id"))
        n_fills = n_orders = 0
        for k, d in enumerate(todo):
            res = process_session(state, d, market, strategy, cfg, cal, sharpe_floor=floor, reconciliation_ok=True)
            self._persist_session(state, res, cfg)
            n_fills += len(res.fills)
            n_orders += len(res.new_orders)
            if progress_cb:
                progress_cb((k + 1) / len(todo))
        log.info("paper run %s: %d sessions, %d fills, %d new orders", self.account_id, len(todo), n_fills, n_orders)
        return {"status": "RUNNING", "sessions_processed": int(len(todo)), "fills": n_fills, "new_orders": n_orders,
                "last_processed_date": str(todo[-1].date()), "risk_status": state.risk.status}

    def _sharpe_floor(self, run_id: str | None) -> float | None:
        if not run_id:
            return None
        from backtesting.engine import load_run

        r = load_run(self.db_path, run_id)
        if not r:
            return None
        return sharpe_floor_from_backtest(r["equity"]["equity"])

    def _persist_session(self, state: PortfolioState, res, cfg: StrategyConfig) -> None:
        d = res.date
        scope = f"paper:{self.account_id}"
        with connect(self.db_path) as con:
            con.execute("BEGIN TRANSACTION")
            try:
                # orders: newly created + status changes of executed/cancelled ones
                filled_ids = {f.order_id for f in res.fills}
                touched = list(res.cancelled) + [o for o in res.new_orders]
                rows = order_rows(touched, self.account_id)
                if not rows.empty:
                    upsert_df_tx(con, "paper_trading_orders", rows, ["order_id"])
                if filled_ids:
                    con.execute(f"UPDATE paper_trading_orders SET status = 'FILLED' WHERE order_id IN "
                                f"({','.join('?' * len(filled_ids))})", list(filled_ids))
                if res.fills:
                    fdf = pd.DataFrame([{**f.__dict__, "fill_date": f.date, "account_id": self.account_id,
                                         "simulated": True, "created_at": _now()} for f in res.fills])
                    insert_df(con, "paper_trading_fills", fdf)
                if res.closed:
                    cdf = pd.DataFrame(res.closed)
                    cdf["account_id"] = self.account_id
                    upsert_df_tx(con, "paper_closed_trades", cdf, ["account_id", "trade_id"])
                # positions snapshot
                con.execute("DELETE FROM portfolio_positions WHERE account_id = ?", [self.account_id])
                if state.positions:
                    pdf = pd.DataFrame([{
                        "account_id": self.account_id, "ticker": p.ticker, "event_id": p.event_id, "units": p.units,
                        "shares": p.shares, "entry_date": p.entry_date.date(), "entry_price": p.entry_price,
                        "entry_adj_price": p.entry_adj_price, "entry_notional": p.entry_notional,
                        "entry_cost": p.entry_cost, "planned_exit_date": p.planned_exit_date.date(),
                        "sector": p.sector, "market_cap": p.market_cap, "target_weight": p.target_weight,
                        "last_price": p.last_price, "last_adj_price": p.last_adj_price,
                        "last_date": p.last_date.date() if p.last_date is not None else None,
                        "signal_json": json.dumps({**p.signal, "_bench_at_entry": p.bench_at_entry}, default=str),
                    } for p in state.positions.values()])
                    insert_df(con, "portfolio_positions", pdf)
                row = dict(res.equity_row)
                con.execute("INSERT OR REPLACE INTO paper_equity VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            [self.account_id, d.date(), row["equity"], row["cash"], row["positions_value"],
                             row["n_positions"], row["benchmark"] if np.isfinite(row["benchmark"]) else None,
                             row["drawdown"], row["risk_status"]])
                # risk metrics
                eq_series = pd.Series(state.equity_history, index=state.equity_dates)
                snap = portfolio_risk_snapshot(eq_series, {t: p.value for t, p in state.positions.items()},
                                               {t: p.sector for t, p in state.positions.items()}, state.cash)
                con.execute("INSERT OR REPLACE INTO risk_metrics VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            [scope, d.date(), snap["equity"], snap["drawdown"], _f(snap["vol_20d"]), _f(snap["vol_60d"]),
                             _f(snap["sharpe_6m"]), snap["gross_exposure"], snap["cash_weight"],
                             snap["max_position_weight"], snap["max_sector_weight"], snap["max_sector"],
                             snap["n_positions"], state.risk.status, json.dumps(snap["sector_weights"])])
                for e in res.risk_events:
                    con.execute("INSERT INTO risk_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, FALSE)",
                                [_now(), scope, d.date(), e.trigger, e.action, e.severity, _f(e.value), _f(e.threshold),
                                 e.explanation])
                con.execute("""UPDATE paper_accounts SET cash = ?, last_processed_date = ?, peak_equity = ?,
                               cum_costs = ?, realized_pnl = ?, risk_status = ?, updated_at = ? WHERE account_id = ?""",
                            [state.cash, d.date(), state.peak_equity, state.cum_costs, state.realized_pnl,
                             state.risk.status, _now(), self.account_id])
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK")
                raise


def _f(x):
    try:
        return None if x is None or not np.isfinite(x) else float(x)
    except TypeError:
        return None


def upsert_df_tx(con, table: str, df: pd.DataFrame, keys: list[str]) -> None:
    """Upsert inside an already-open transaction."""
    df = df.drop_duplicates(subset=keys, keep="last")
    cols = [c for c in df.columns if c in [r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()]]
    con.register("_u", df[cols])
    on = " AND ".join(f"t.{k} = s.{k}" for k in keys)
    con.execute(f"DELETE FROM {table} t USING _u s WHERE {on}")
    con.execute(f"INSERT INTO {table} ({', '.join(cols)}) SELECT {', '.join(cols)} FROM _u")
    con.unregister("_u")
