"""Append-only experiment ledger.

Every tested hypothesis / parameter variant gets a new row. Rows are never
updated or deleted by application code: a retirement, re-test or holdout
evaluation is a *new* row that references the hypothesis. Each row stores a
SHA-256 chained over the previous row's hash and its own content, so any
tampering with history is detectable (``verify_chain``).
"""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from core.database import connect


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    return o


def trial_count(db_path: Path, hypothesis_id: str | None = None) -> int:
    """Hypothesis-level trials. Stochastic-discovery bookkeeping rows (kind 'sade_*') are excluded here; the
    discovery engine counts its own candidate trials (see stochastic_discovery.registry.store.trial_counts)."""
    with connect(db_path, read_only=True) as con:
        if hypothesis_id:
            return int(con.execute("SELECT COUNT(*) FROM experiment_ledger WHERE hypothesis_id = ? AND kind <> 'note' "
                                   "AND kind NOT LIKE 'sade_%'",
                                   [hypothesis_id]).fetchone()[0])
        return int(con.execute("SELECT COUNT(*) FROM experiment_ledger WHERE kind <> 'note' "
                               "AND kind NOT LIKE 'sade_%'").fetchone()[0])


def record_experiment(db_path: Path, hypothesis_id: str | None, kind: str, feature_formula: str | None,
                      params: dict, results: dict | None = None, validation: dict | None = None,
                      status: str = "recorded", test_start=None, test_end=None, backtest_run_id: str | None = None,
                      retirement_reason: str | None = None, data_mode: str | None = None, notes: str | None = None) -> str:
    eid = f"exp_{datetime.now():%Y%m%d%H%M%S}_{uuid.uuid4().hex[:6]}"
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    with connect(db_path) as con:
        prev = con.execute("SELECT row_sha FROM experiment_ledger ORDER BY created_at DESC, experiment_id DESC LIMIT 1").fetchone()
        n = int(con.execute("SELECT COUNT(*) FROM experiment_ledger WHERE kind <> 'note'").fetchone()[0])
        row = {
            "experiment_id": eid, "hypothesis_id": hypothesis_id, "kind": kind, "feature_formula": feature_formula,
            "params_json": json.dumps(_clean(params), sort_keys=True, default=str), "created_at": now,
            "test_start": pd.Timestamp(test_start).date() if test_start is not None else None,
            "test_end": pd.Timestamp(test_end).date() if test_end is not None else None,
            "trial_number": n + 1 if kind != "note" else None, "backtest_run_id": backtest_run_id,
            "results_json": json.dumps(_clean(results or {}), sort_keys=True, default=str),
            "validation_json": json.dumps(_clean(validation or {}), sort_keys=True, default=str),
            "status": status, "retirement_reason": retirement_reason, "data_mode": data_mode, "notes": notes,
        }
        payload = (prev[0] if prev else "") + json.dumps({k: v for k, v in row.items() if k != "created_at"},
                                                          sort_keys=True, default=str)
        row["row_sha"] = hashlib.sha256(payload.encode()).hexdigest()
        cols = list(row)
        con.execute(f"INSERT INTO experiment_ledger ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                    [row[c] for c in cols])
    return eid


def load_ledger(db_path: Path, hypothesis_id: str | None = None) -> pd.DataFrame:
    sql = "SELECT * FROM experiment_ledger"
    params = []
    if hypothesis_id:
        sql += " WHERE hypothesis_id = ?"
        params.append(hypothesis_id)
    sql += " ORDER BY created_at"
    with connect(db_path, read_only=True) as con:
        return con.execute(sql, params).df()


def verify_chain(db_path: Path) -> tuple[bool, int]:
    """Recompute the hash chain. Returns (ok, index of first bad row or -1)."""
    df = load_ledger(db_path)
    prev = ""
    for i, r in enumerate(df.to_dict("records")):
        row = {k: v for k, v in r.items() if k not in ("row_sha", "created_at")}
        for k in ("test_start", "test_end"):
            if row.get(k) is not None and not pd.isna(row[k]):
                row[k] = pd.Timestamp(row[k]).date()
            else:
                row[k] = None
        for k, v in list(row.items()):
            if isinstance(v, float) and np.isnan(v):
                row[k] = None
            elif isinstance(v, (np.integer,)):
                row[k] = int(v)
        if row.get("trial_number") is not None:
            row["trial_number"] = int(row["trial_number"])
        payload = prev + json.dumps(row, sort_keys=True, default=str)
        if hashlib.sha256(payload.encode()).hexdigest() != r["row_sha"]:
            return False, i
        prev = r["row_sha"]
    return True, -1
