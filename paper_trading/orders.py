"""Order persistence helpers for the paper account."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from core.database import connect
from core.simulation import Order


def order_rows(orders: list[Order], account_id: str) -> pd.DataFrame:
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    rows = []
    for o in orders:
        rows.append({
            "order_id": o.order_id, "account_id": account_id, "created_at": now,
            "decision_date": pd.Timestamp(o.decision_date).date(), "execution_date": pd.Timestamp(o.execution_date).date(),
            "ticker": o.ticker, "side": o.side, "order_type": o.order_type, "notional": o.notional, "units": o.units,
            "reason": o.reason, "event_id": o.event_id, "status": o.status, "status_detail": o.status_detail,
            "signal_json": json.dumps({**o.signal, "_target_weight": o.target_weight,
                                       "_planned_exit_date": str(o.planned_exit_date.date()) if o.planned_exit_date is not None else None,
                                       "_sector": o.sector, "_market_cap": o.market_cap}, default=str),
            "simulated": True,
        })
    return pd.DataFrame(rows)


def load_pending_orders(db_path: Path, account_id: str) -> list[Order]:
    with connect(db_path, read_only=True) as con:
        df = con.execute("SELECT * FROM paper_trading_orders WHERE account_id = ? AND status = 'PENDING' "
                         "ORDER BY created_at", [account_id]).df()
    out = []
    for r in df.itertuples():
        sig = json.loads(r.signal_json or "{}")
        ped = sig.pop("_planned_exit_date", None)
        out.append(Order(
            order_id=r.order_id, decision_date=pd.Timestamp(r.decision_date), execution_date=pd.Timestamp(r.execution_date),
            ticker=r.ticker, side=r.side, order_type=r.order_type, notional=float(r.notional or 0),
            units=float(r.units or 0), reason=r.reason, event_id=r.event_id, signal=sig,
            target_weight=float(sig.pop("_target_weight", 0) or 0),
            planned_exit_date=pd.Timestamp(ped) if ped else None, sector=sig.pop("_sector", "Unknown") or "Unknown",
            market_cap=float(sig.pop("_market_cap", float("nan")) or float("nan")), status="PENDING"))
    return out
