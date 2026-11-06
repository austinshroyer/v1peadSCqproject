"""Portfolio-level risk monitoring and kill-switch logic.

| Trigger                                         | Status          | Action                          |
|-------------------------------------------------|-----------------|---------------------------------|
| drawdown > dd_reduce_threshold (12%)            | REDUCED         | new position sizes × 0.5        |
| drawdown > dd_stop_threshold (20%)              | NO_NEW_ENTRIES  | no new entries; book runs off   |
| 6-month Sharpe < reference backtest 5th pct.    | PAUSED          | no new entries; flag for review |
| paper reconciliation mismatch                   | HALTED          | paper trading halted            |

Statuses are ordered by severity; the most severe active trigger wins.
Status transitions are returned as ``RiskEvent``s so they can be logged and
explained in the UI. The same function is used in backtests and paper
trading (paper adds the reconciliation trigger).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config.settings import StrategyConfig

SEVERITY = {"NORMAL": 0, "REDUCED": 1, "PAUSED": 2, "NO_NEW_ENTRIES": 3, "HALTED": 4}
STATUS_TEXT = {
    "NORMAL": "Operating normally",
    "REDUCED": "Reduced exposure – new positions sized at 50%",
    "NO_NEW_ENTRIES": "Stopped new entries – existing positions running off",
    "PAUSED": "Paused – performance below historical expectations, investigate",
    "HALTED": "Halted – reconciliation mismatch must be resolved",
}


@dataclass
class RiskEvent:
    date: pd.Timestamp
    trigger: str
    action: str
    severity: str
    value: float
    threshold: float
    explanation: str


@dataclass
class RiskState:
    status: str = "NORMAL"
    size_mult: float = 1.0
    allow_entries: bool = True
    drawdown: float = 0.0
    sharpe_6m: float = float("nan")
    active_triggers: list[str] = field(default_factory=list)


def rolling_sharpe(returns: np.ndarray, window: int) -> float:
    r = returns[-window:]
    r = r[np.isfinite(r)]
    if len(r) < max(20, window // 2) or r.std(ddof=1) == 0:
        return float("nan")
    return float(r.mean() / r.std(ddof=1) * np.sqrt(252))


def evaluate_risk(equity_history: list[float], peak: float, cfg: StrategyConfig, date,
                  prev_status: str = "NORMAL", sharpe_floor: float | None = None,
                  reconciliation_ok: bool = True) -> tuple[RiskState, list[RiskEvent]]:
    eq = float(equity_history[-1]) if equity_history else 0.0
    dd = 1 - eq / peak if peak > 0 else 0.0
    st = RiskState(drawdown=dd)
    triggers: list[tuple[str, str, float, float, str]] = []
    if cfg.enable_risk_overlays:
        buf = cfg.dd_recovery_buffer
        stop_th = cfg.dd_stop_threshold - (buf if prev_status == "NO_NEW_ENTRIES" else 0.0)
        red_th = cfg.dd_reduce_threshold - (buf if prev_status in ("REDUCED", "NO_NEW_ENTRIES") else 0.0)
        if dd > stop_th:
            triggers.append(("NO_NEW_ENTRIES", "drawdown_stop", dd, cfg.dd_stop_threshold,
                             f"Drawdown {dd:.1%} exceeds {cfg.dd_stop_threshold:.0%}: new entries stopped, "
                             "existing positions allowed to run off."))
        elif dd > red_th:
            triggers.append(("REDUCED", "drawdown_reduce", dd, cfg.dd_reduce_threshold,
                             f"Drawdown {dd:.1%} exceeds {cfg.dd_reduce_threshold:.0%}: new position sizes cut by "
                             f"{1 - cfg.dd_reduce_factor:.0%}."))
        if sharpe_floor is not None and np.isfinite(sharpe_floor) and len(equity_history) > cfg.sharpe_pause_lookback_days:
            eqa = np.asarray(equity_history, dtype=float)
            rets = eqa[1:] / eqa[:-1] - 1
            sh = rolling_sharpe(rets, cfg.sharpe_pause_lookback_days)
            st.sharpe_6m = sh
            if np.isfinite(sh) and sh < sharpe_floor:
                triggers.append(("PAUSED", "sharpe_below_p5", sh, sharpe_floor,
                                 f"6-month Sharpe {sh:.2f} is below the reference backtest's 5th percentile "
                                 f"({sharpe_floor:.2f}). New entries paused pending investigation."))
    if not reconciliation_ok:
        triggers.append(("HALTED", "reconciliation_mismatch", 1.0, 0.0,
                         "Paper-trading positions do not reconcile with the order/fill ledger. Trading halted."))
    status = "NORMAL"
    for s, *_ in triggers:
        if SEVERITY[s] > SEVERITY[status]:
            status = s
    st.status = status
    st.active_triggers = [t[1] for t in triggers]
    st.size_mult = cfg.dd_reduce_factor if status == "REDUCED" else 1.0
    st.allow_entries = status in ("NORMAL", "REDUCED")
    events: list[RiskEvent] = []
    if status != prev_status:
        if triggers:
            top = max(triggers, key=lambda t: SEVERITY[t[0]])
            events.append(RiskEvent(pd.Timestamp(date), top[1], status, "warning" if status == "REDUCED" else "critical",
                                    top[2], top[3], top[4]))
        else:
            events.append(RiskEvent(pd.Timestamp(date), "recovered", "NORMAL", "info", dd, cfg.dd_reduce_threshold,
                                    f"Risk triggers cleared (drawdown {dd:.1%}); normal operation resumed."))
    return st, events


def portfolio_risk_snapshot(equity_curve: pd.Series, positions_value: dict[str, float], sectors: dict[str, str],
                            cash: float) -> dict:
    eq = float(equity_curve.iloc[-1]) if len(equity_curve) else cash
    rets = equity_curve.pct_change().dropna()
    pv = sum(positions_value.values())
    sec: dict[str, float] = {}
    for t, v in positions_value.items():
        sec[sectors.get(t, "Unknown")] = sec.get(sectors.get(t, "Unknown"), 0.0) + v
    max_sec = max(sec.items(), key=lambda kv: kv[1]) if sec else ("-", 0.0)
    return {
        "equity": eq,
        "drawdown": float(1 - eq / equity_curve.cummax().iloc[-1]) if len(equity_curve) else 0.0,
        "vol_20d": float(rets.tail(20).std() * np.sqrt(252)) if len(rets) >= 5 else float("nan"),
        "vol_60d": float(rets.tail(60).std() * np.sqrt(252)) if len(rets) >= 20 else float("nan"),
        "sharpe_6m": rolling_sharpe(rets.to_numpy(), 126),
        "gross_exposure": pv / eq if eq > 0 else 0.0,
        "cash_weight": cash / eq if eq > 0 else 1.0,
        "max_position_weight": max(positions_value.values()) / eq if positions_value and eq > 0 else 0.0,
        "max_sector_weight": max_sec[1] / eq if eq > 0 else 0.0,
        "max_sector": max_sec[0],
        "n_positions": len(positions_value),
        "sector_weights": {k: v / eq for k, v in sec.items()} if eq > 0 else {},
    }


def sharpe_floor_from_backtest(equity: pd.Series, window: int = 126, pct: float = 5.0) -> float:
    """5th percentile of rolling 6-month Sharpe in a reference backtest."""
    rets = equity.pct_change().dropna()
    if len(rets) < window + 20:
        return float("nan")
    roll = rets.rolling(window).apply(lambda x: x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else np.nan, raw=True)
    roll = roll.dropna()
    return float(np.percentile(roll, pct)) if len(roll) else float("nan")
