"""Paper-account reconciliation.

Re-derives cash and positions from the immutable fill ledger and compares
them with the persisted account state. Any mismatch beyond tolerance halts
paper trading (risk trigger "Position mismatch during reconciliation").

    cash_ledger  = initial − Σ(buy notional + cost) + Σ(sell notional − cost)
    units_ledger = Σ buy units − Σ sell units           (per ticker)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from core.database import connect

CASH_TOL = 0.01  # dollars
UNIT_TOL = 1e-6


def reconcile(db_path: Path, account_id: str) -> dict:
    with connect(db_path, read_only=True) as con:
        acct = con.execute("SELECT initial_capital, cash FROM paper_accounts WHERE account_id = ?", [account_id]).fetchone()
        fills = con.execute("SELECT ticker, side, units, notional, cost FROM paper_trading_fills WHERE account_id = ?",
                            [account_id]).df()
        pos = con.execute("SELECT ticker, units FROM portfolio_positions WHERE account_id = ?", [account_id]).df()
    if acct is None:
        return {"ok": False, "issues": ["account not found"]}
    initial, cash = float(acct[0]), float(acct[1])
    issues: list[str] = []
    if fills.empty:
        cash_ledger = initial
        units_ledger = pd.Series(dtype=float)
    else:
        buy = fills["side"] == "BUY"
        cash_ledger = initial - (fills.loc[buy, "notional"] + fills.loc[buy, "cost"]).sum() \
            + (fills.loc[~buy, "notional"] - fills.loc[~buy, "cost"]).sum()
        signed = fills["units"].where(buy, -fills["units"])
        units_ledger = signed.groupby(fills["ticker"]).sum()
        units_ledger = units_ledger[units_ledger.abs() > UNIT_TOL]
    if abs(cash_ledger - cash) > CASH_TOL:
        issues.append(f"cash {cash:,.2f} ≠ ledger {cash_ledger:,.2f}")
    held = pos.set_index("ticker")["units"] if not pos.empty else pd.Series(dtype=float)
    for t in sorted(set(units_ledger.index) | set(held.index)):
        a, b = float(held.get(t, 0.0)), float(units_ledger.get(t, 0.0))
        if abs(a - b) > max(UNIT_TOL, 1e-9 * abs(b)):
            issues.append(f"{t}: position {a:.6f} units ≠ ledger {b:.6f}")
    return {"ok": not issues, "issues": issues, "cash_ledger": cash_ledger, "cash": cash,
            "n_positions": int(len(held)), "n_ledger_positions": int(len(units_ledger))}
