"""Shared strategy + simulation step used by BOTH the backtester and paper trading.

One trading session is processed by ``process_session``:

  1. Fill orders scheduled for this session (decided after the previous close):
       MOO sells → MOO buys → MOC sells. Buys that cannot fill expire; sells
       that cannot fill are re-issued next session.
  2. Force-close positions whose data has ended (delisting / missing data).
  3. Mark positions to market at the close (total-return prices).
  4. Evaluate portfolio-level risk controls.
  5. After the close, ``PEADStrategy.decide`` creates orders for the next
     session using only information observable at this close.

The backtest engine simply calls ``process_session`` for every historical
session; the paper-trading engine calls it for each new session since its
last run, persisting state in DuckDB between runs. This is what guarantees
backtest/paper consistency.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from backtesting.costs import estimate_cost
from config.settings import StrategyConfig
from core.calendar import TradingCalendar, session_close_utc
from core.market import Bar, MarketPanel
from core.portfolio import size_entries
from core.risk import RiskEvent, RiskState, evaluate_risk
from core.universe import mcap_bucket

def _new_id(prefix: str) -> str:
    return f"{prefix}{uuid.uuid4().hex[:14]}"


# --------------------------------------------------------------------------
# State objects
# --------------------------------------------------------------------------
@dataclass
class Position:
    ticker: str
    event_id: str
    units: float  # total-return units (value = units × adj_close)
    shares: float  # indicative share count at entry (notional / price)
    entry_date: pd.Timestamp
    entry_price: float
    entry_adj_price: float
    entry_notional: float
    entry_cost: float
    planned_exit_date: pd.Timestamp
    sector: str
    market_cap: float
    target_weight: float
    signal: dict = field(default_factory=dict)
    last_adj_price: float = float("nan")
    last_price: float = float("nan")
    last_date: pd.Timestamp | None = None
    bench_at_entry: float = float("nan")

    @property
    def value(self) -> float:
        p = self.last_adj_price if np.isfinite(self.last_adj_price) else self.entry_adj_price
        return self.units * p


@dataclass
class Order:
    order_id: str
    decision_date: pd.Timestamp
    execution_date: pd.Timestamp
    ticker: str
    side: str  # BUY / SELL
    order_type: str  # MOO / MOC
    notional: float = 0.0
    units: float = 0.0
    reason: str = ""
    event_id: str | None = None
    signal: dict = field(default_factory=dict)
    target_weight: float = 0.0
    planned_exit_date: pd.Timestamp | None = None
    sector: str = "Unknown"
    market_cap: float = float("nan")
    status: str = "PENDING"
    status_detail: str = ""


@dataclass
class Fill:
    fill_id: str
    order_id: str
    date: pd.Timestamp
    ticker: str
    side: str
    price: float
    adj_price: float
    units: float
    shares: float
    notional: float
    cost: float
    cost_bps: float
    spread_bps: float
    impact_bps: float
    spread_source: str
    reason: str = ""


@dataclass
class PortfolioState:
    cash: float
    initial_capital: float
    positions: dict[str, Position] = field(default_factory=dict)
    pending: list[Order] = field(default_factory=list)
    peak_equity: float = 0.0
    equity_history: list[float] = field(default_factory=list)
    equity_dates: list[pd.Timestamp] = field(default_factory=list)
    traded_events: set = field(default_factory=set)
    cum_costs: float = 0.0
    realized_pnl: float = 0.0
    risk: RiskState = field(default_factory=RiskState)

    def positions_value(self) -> float:
        return float(sum(p.value for p in self.positions.values()))

    def equity(self) -> float:
        return self.cash + self.positions_value()


@dataclass
class SessionResult:
    date: pd.Timestamp
    fills: list[Fill]
    closed: list[dict]
    risk_events: list[RiskEvent]
    new_orders: list[Order]
    equity_row: dict
    cancelled: list[Order]


# --------------------------------------------------------------------------
# Strategy
# --------------------------------------------------------------------------
class PEADStrategy:
    """Turns the signal table into orders. Pure function of (state, close-of-day info)."""

    def __init__(self, cfg: StrategyConfig, signals: pd.DataFrame, cal: TradingCalendar) -> None:
        self.cfg = cfg
        self.cal = cal
        s = signals.copy() if signals is not None else pd.DataFrame()
        if not s.empty:
            for c in ("entry_date", "observable_date", "projected_next_earnings", "day0"):
                s[c] = pd.to_datetime(s[c])
            s["available_time_utc"] = pd.to_datetime(s["available_time_utc"])
        self.signals = s
        sel = s[s["selected"].fillna(False).astype(bool)] if not s.empty else s
        self.by_entry: dict[pd.Timestamp, pd.DataFrame] = {k: g for k, g in sel.groupby("entry_date")} if not sel.empty else {}
        # all announcements per ticker (any universe status) for "new earnings observed" exits
        if not s.empty:
            self.ann_by_ticker = {t: g.sort_values("available_time_utc")[["event_id", "available_time_utc"]]
                                  for t, g in s.groupby("ticker")}
        else:
            self.ann_by_ticker = {}

    def planned_exit(self, entry: pd.Timestamp, projected_next: pd.Timestamp | None) -> tuple[pd.Timestamp | None, str]:
        hold_exit = self.cal.offset(entry, self.cfg.holding_days)
        reason = "holding_period"
        best = hold_exit
        if self.cfg.exit_before_next_earnings and projected_next is not None and pd.notna(projected_next):
            i = self.cal.index_on_or_after(projected_next)
            if i is not None:
                pre = self.cal.session(i - self.cfg.earnings_exit_buffer_days)
                if pre is not None and (best is None or pre < best):
                    best, reason = pre, "pre_earnings"
        return best, reason

    def _new_earnings_since(self, ticker: str, after_utc: pd.Timestamp, until_utc: pd.Timestamp, own_event: str) -> str | None:
        g = self.ann_by_ticker.get(ticker)
        if g is None:
            return None
        m = g[(g["available_time_utc"] > after_utc) & (g["available_time_utc"] <= until_utc) & (g["event_id"] != own_event)]
        return None if m.empty else str(m.iloc[0]["event_id"])

    def decide(self, state: PortfolioState, d: pd.Timestamp, market: MarketPanel, risk: RiskState) -> list[Order]:
        cfg = self.cfg
        nxt = self.cal.next_session(d)
        if nxt is None:
            return []
        orders: list[Order] = []
        close_utc = session_close_utc(d)
        # ---- exits --------------------------------------------------------
        for t, p in state.positions.items():
            reason, otype = None, "MOC"
            if p.planned_exit_date is not None and p.planned_exit_date <= nxt:
                reason = p.signal.get("exit_reason_planned", "holding_period")
            new_ev = self._new_earnings_since(t, session_close_utc(p.entry_date) - pd.Timedelta(days=0), close_utc, p.event_id)
            if new_ev is not None:
                reason, otype = "new_earnings_observed", "MOO"
            if cfg.stop_loss_pct and np.isfinite(p.last_adj_price) and p.entry_adj_price > 0:
                if p.last_adj_price / p.entry_adj_price - 1 <= -abs(cfg.stop_loss_pct):
                    reason, otype = "stop_loss", "MOO"
            if reason:
                orders.append(Order(_new_id("O"), d, nxt, t, "SELL", otype, units=p.units, reason=reason,
                                    event_id=p.event_id, sector=p.sector))
        # ---- entries ------------------------------------------------------
        if risk.allow_entries:
            frames = []
            k = 0
            day = nxt
            while day is not None and k <= cfg.max_entry_delay_days:
                g = self.by_entry.get(pd.Timestamp(day))
                if g is not None:
                    frames.append(g)
                day = self.cal.prev_session(day)
                k += 1
                if day is not None and day <= d - pd.Timedelta(days=30):
                    break
            if frames:
                cands = pd.concat(frames)
                cands = cands[~cands["event_id"].isin(state.traded_events)]
                held = set(state.positions) | {o.ticker for o in orders}
                cands = cands[~cands["ticker"].isin(held)]
                # point-in-time guard: only signals observable by this close
                cands = cands[cands["observable_date"] <= d]
                if cands["entry_date"].gt(nxt).any():
                    raise AssertionError("look-ahead: candidate entry after next session")
                if not cands.empty:
                    cands = cands.drop_duplicates("ticker", keep="first").copy()
                    cands["vol60"] = [market.last_valid("vol60", t, d) for t in cands["ticker"]]
                    cands["adv20"] = [market.last_valid("adv20", t, d) for t in cands["ticker"]]
                    equity = state.equity()
                    sw: dict[str, float] = {}
                    for p in state.positions.values():
                        sw[p.sector] = sw.get(p.sector, 0.0) + p.value / equity
                    for o in orders:  # positions being sold next session no longer count
                        if o.side == "SELL" and o.ticker in state.positions:
                            p = state.positions[o.ticker]
                            sw[p.sector] = sw.get(p.sector, 0.0) - p.value / equity
                    n_after_exits = len(state.positions) - sum(1 for o in orders if o.side == "SELL")
                    sized = size_entries(cands, equity, state.cash, sw, n_after_exits, cfg, risk.size_mult)
                    by_ev = cands.set_index("event_id")
                    for se in sized:
                        r = by_ev.loc[se.event_id]
                        exit_d, exit_reason = self.planned_exit(nxt, r.get("projected_next_earnings"))
                        if exit_d is None or exit_d <= nxt:
                            continue  # too close to the next announcement to hold
                        sig = {k2: (None if (isinstance(v, float) and not np.isfinite(v)) else v) for k2, v in {
                            "event_id": se.event_id, "sue": r.get("sue"), "sue_raw": r.get("sue_raw"),
                            "ear": r.get("ear"), "z_sue": r.get("z_sue"), "z_ear": r.get("z_ear"),
                            "composite": r.get("composite"), "rank_pct": r.get("rank_pct"),
                            "eps": r.get("eps"), "expected_eps": r.get("expected_eps"),
                            "observable_date": str(pd.Timestamp(r.get("observable_date")).date()),
                            "available_time_utc": str(r.get("available_time_utc")), "timing": r.get("timing"),
                            "market_cap": r.get("market_cap"), "vol60": r.get("vol60"), "adv20": r.get("adv20"),
                            "sizing_binding": ",".join(se.binding), "exit_reason_planned": exit_reason,
                        }.items()}
                        orders.append(Order(_new_id("O"), d, nxt, se.ticker, "BUY", "MOO", notional=se.notional,
                                            reason="pead_entry", event_id=se.event_id, signal=sig,
                                            target_weight=se.target_weight, planned_exit_date=exit_d,
                                            sector=r.get("sector") or "Unknown",
                                            market_cap=float(r.get("market_cap") or np.nan)))
        return orders


# --------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------
def _exec_price(bar: Bar, order_type: str, cfg: StrategyConfig) -> float:
    if order_type == "MOC":
        return bar.close
    if cfg.entry_price_mode == "vwap_proxy":
        return (bar.open + bar.high + bar.low + bar.close) / 4.0
    return bar.open


def simulate_fill(order: Order, bar: Bar | None, market: MarketPanel, cfg: StrategyConfig,
                  position: Position | None = None) -> Fill | None:
    """Simulated fill. Returns None if the security did not trade."""
    if bar is None:
        return None
    px = _exec_price(bar, order.order_type, cfg)
    if not np.isfinite(px) or px <= 0:
        return None
    adj_px = px * bar.adj_factor
    d = order.execution_date
    vol = market.last_valid("vol60", order.ticker, d, 5)
    adv = market.last_valid("adv20", order.ticker, d, 5)
    cs = market.last_valid("cs_spread20", order.ticker, d, 5)
    if order.side == "BUY":
        notional = order.notional
        units = notional / adj_px
    else:
        units = position.units if position is not None else order.units
        notional = units * adj_px
    ce = estimate_cost(notional, px, cs, vol, adv, cfg.impact_k, cfg.default_spread_bps, cfg.commission_per_share,
                       cfg.cost_multiplier)
    return Fill(_new_id("F"), order.order_id, pd.Timestamp(d), order.ticker, order.side, float(px), float(adj_px),
                float(units), float(notional / px), float(notional), float(ce.total_dollars), float(ce.total_bps),
                float(ce.spread_bps), float(ce.impact_bps), ce.spread_source, order.reason)


def _close_position(state: PortfolioState, p: Position, fill: Fill, reason: str, market: MarketPanel) -> dict:
    proceeds = fill.notional
    state.cash += proceeds - fill.cost
    state.cum_costs += fill.cost
    gross = proceeds - p.entry_notional
    net = gross - p.entry_cost - fill.cost
    state.realized_pnl += net
    b_exit = market.bench_value(fill.date)
    bret = (b_exit / p.bench_at_entry - 1) if np.isfinite(b_exit) and np.isfinite(p.bench_at_entry) and p.bench_at_entry > 0 else np.nan
    del state.positions[p.ticker]
    return {
        "trade_id": f"{p.event_id}:{p.ticker}", "ticker": p.ticker, "event_id": p.event_id, "sector": p.sector,
        "entry_date": p.entry_date, "exit_date": fill.date, "entry_price": p.entry_price, "exit_price": fill.price,
        "units": p.units, "entry_notional": p.entry_notional, "exit_notional": proceeds, "entry_cost": p.entry_cost,
        "exit_cost": fill.cost, "gross_pnl": gross, "net_pnl": net,
        "net_return": net / p.entry_notional if p.entry_notional else np.nan,
        "gross_return": gross / p.entry_notional if p.entry_notional else np.nan,
        "benchmark_return": bret, "exit_reason": reason, "market_cap": p.market_cap,
        "mcap_bucket": mcap_bucket(p.market_cap), "composite": p.signal.get("composite"),
        "sue": p.signal.get("sue"), "ear": p.signal.get("ear"), "spread_source": fill.spread_source,
        "holding_days": None,
    }


def process_session(state: PortfolioState, d: pd.Timestamp, market: MarketPanel, strategy: PEADStrategy,
                    cfg: StrategyConfig, cal: TradingCalendar, sharpe_floor: float | None = None,
                    reconciliation_ok: bool = True, decide: bool = True) -> SessionResult:
    d = pd.Timestamp(d)
    fills: list[Fill] = []
    closed: list[dict] = []
    cancelled: list[Order] = []
    carry: list[Order] = []
    due = [o for o in state.pending if o.execution_date <= d]
    later = [o for o in state.pending if o.execution_date > d]
    stage = {("SELL", "MOO"): 0, ("BUY", "MOO"): 1, ("SELL", "MOC"): 2, ("BUY", "MOC"): 3}
    for o in sorted(due, key=lambda o: stage.get((o.side, o.order_type), 9)):
        if o.execution_date < d and o.side == "BUY":
            o.status, o.status_detail = "EXPIRED", "execution session passed"
            cancelled.append(o)
            continue
        bar = market.bar(o.ticker, d)
        if o.side == "SELL":
            p = state.positions.get(o.ticker)
            if p is None:
                o.status, o.status_detail = "CANCELLED", "no position"
                cancelled.append(o)
                continue
            f = simulate_fill(o, bar, market, cfg, p)
            if f is None:
                o.status, o.status_detail = "UNFILLED", "no trade on session; will retry"
                cancelled.append(o)
                continue
            o.status = "FILLED"
            rec = _close_position(state, p, f, o.reason, market)
            rec["holding_days"] = cal.sessions_between(p.entry_date, d)
            fills.append(f)
            closed.append(rec)
        else:
            if o.ticker in state.positions:
                o.status, o.status_detail = "CANCELLED", "already held"
                cancelled.append(o)
                continue
            f = simulate_fill(o, bar, market, cfg)
            if f is None:
                o.status, o.status_detail = "EXPIRED", "no trade on entry session"
                cancelled.append(o)
                continue
            total = f.notional + f.cost
            if total > state.cash + 1e-6:
                scale = max(0.0, (state.cash) / total)
                if scale * f.notional < cfg.min_position_dollars:
                    o.status, o.status_detail = "REJECTED", "insufficient cash"
                    cancelled.append(o)
                    continue
                f.notional *= scale
                f.units *= scale
                f.shares *= scale
                f.cost *= scale
            state.cash -= f.notional + f.cost
            state.cum_costs += f.cost
            state.positions[o.ticker] = Position(
                ticker=o.ticker, event_id=o.event_id or "", units=f.units, shares=f.shares, entry_date=d,
                entry_price=f.price, entry_adj_price=f.adj_price, entry_notional=f.notional, entry_cost=f.cost,
                planned_exit_date=o.planned_exit_date, sector=o.sector, market_cap=o.market_cap,
                target_weight=o.target_weight, signal=o.signal, last_adj_price=f.adj_price, last_price=f.price,
                last_date=d, bench_at_entry=market.bench_value(cal.prev_session(d) or d))
            state.traded_events.add(o.event_id)
            o.status = "FILLED"
            fills.append(f)
    state.pending = later + carry

    # ---- data ended (delisting / vendor gap) ----------------------------
    for t, p in list(state.positions.items()):
        last = market.last_date(t)
        if last is not None and last < d and cal.sessions_between(last, d) >= 5:
            bar = market.bar(t, last)
            if bar is None:
                continue
            o = Order(_new_id("O"), d, last, t, "SELL", "MOC", units=p.units, reason="data_ended")
            f = simulate_fill(o, bar, market, cfg, p)
            if f is not None:
                f.date = d
                rec = _close_position(state, p, f, "data_ended", market)
                rec["holding_days"] = cal.sessions_between(p.entry_date, last)
                fills.append(f)
                closed.append(rec)

    # ---- mark to market --------------------------------------------------
    for t, p in state.positions.items():
        b = market.bar(t, d)
        if b is not None:
            p.last_adj_price, p.last_price, p.last_date = b.adj_close, b.close, d
    eq = state.equity()
    state.peak_equity = max(state.peak_equity, eq)
    state.equity_history.append(eq)
    state.equity_dates.append(d)

    # ---- risk ---------------------------------------------------------------
    prev = state.risk.status
    risk, events = evaluate_risk(state.equity_history, state.peak_equity, cfg, d, prev, sharpe_floor, reconciliation_ok)
    state.risk = risk

    # ---- decide for next session -----------------------------------------
    new_orders: list[Order] = []
    if decide:
        existing = {(o.ticker, o.side) for o in state.pending}
        for o in strategy.decide(state, d, market, risk):
            if (o.ticker, o.side) not in existing:  # never duplicate an order already pending
                state.pending.append(o)
                new_orders.append(o)
                existing.add((o.ticker, o.side))
    pv = state.positions_value()
    row = {"date": d, "equity": eq, "gross_equity": eq + state.cum_costs, "cash": state.cash, "positions_value": pv,
           "n_positions": len(state.positions), "benchmark": market.bench_value(d),
           "drawdown": 1 - eq / state.peak_equity if state.peak_equity > 0 else 0.0, "risk_status": risk.status}
    return SessionResult(d, fills, closed, events, new_orders, row, cancelled)


def order_to_record(o: Order) -> dict[str, Any]:
    d = asdict(o)
    d["signal_json"] = json.dumps(d.pop("signal"), default=str)
    return d
