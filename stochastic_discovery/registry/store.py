"""Persistence for S-ADE (DuckDB, migration 3). Append-only by convention.

Nothing here deletes or rewrites experimental results. Candidate rows carry a
*current status* pointer; every status change is also appended to
``discovery_events`` so the full history can be reconstructed. Connections are
short-lived so the UI and a background discovery process can share the file.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from core.database import connect, insert_df, upsert_df
from stochastic_discovery.registry.lifecycle import check_transition


def now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def jdump(o) -> str:
    def clean(v):
        if isinstance(v, dict):
            return {str(k): clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        if isinstance(v, np.ndarray):
            return [clean(x) for x in v.tolist()]
        if isinstance(v, (float, np.floating)):
            return float(v) if np.isfinite(v) else None
        if isinstance(v, np.integer):
            return int(v)
        if isinstance(v, (np.bool_,)):
            return bool(v)
        return v
    return json.dumps(clean(o), default=str, sort_keys=True)


def new_id(prefix: str) -> str:
    return f"{prefix}_{datetime.now():%Y%m%d%H%M%S}_{uuid.uuid4().hex[:6]}"


# ------------------------------------------------------------------ runs
def create_run(db: Path, run_id: str, mode: str, cfg_json: str, seed: int, dataset_name: str = "",
               dataset_hash: str = "", data_version: str = "", is_null: bool = False, null_kind: str | None = None,
               status: str = "queued", estimate: dict | None = None) -> None:
    with connect(db) as con:
        con.execute("""INSERT INTO discovery_runs (run_id, mode, status, control, is_null, null_kind, dataset_name,
                       dataset_hash, data_version, config_json, seed, started_at, heartbeat_at, generations_done,
                       n_evaluated, n_new_trials, n_duplicates, eval_seconds, estimate_json)
                       VALUES (?, ?, ?, 'run', ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0, 0, 0, ?)""",
                    [run_id, mode, status, is_null, null_kind, dataset_name, dataset_hash, data_version, cfg_json,
                     seed, now(), now(), jdump(estimate or {})])


def update_run(db: Path, run_id: str, **fields) -> None:
    if not fields:
        return
    cols = ", ".join(f"{k} = ?" for k in fields)
    with connect(db) as con:
        con.execute(f"UPDATE discovery_runs SET {cols} WHERE run_id = ?", list(fields.values()) + [run_id])


def get_run(db: Path, run_id: str) -> dict | None:
    with connect(db, read_only=True) as con:
        df = con.execute("SELECT * FROM discovery_runs WHERE run_id = ?", [run_id]).df()
    return None if df.empty else df.iloc[0].to_dict()


def set_control(db: Path, run_id: str, control: str, actor: str = "user") -> None:
    if control not in ("run", "pause", "terminate"):
        raise ValueError("control must be run|pause|terminate")
    update_run(db, run_id, control=control)
    log_event(db, run_id, None, "run_control", actor, {"control": control})


def get_control(db: Path, run_id: str) -> str:
    with connect(db, read_only=True) as con:
        r = con.execute("SELECT control FROM discovery_runs WHERE run_id = ?", [run_id]).fetchone()
    return r[0] if r else "terminate"


# ------------------------------------------------------------------ events / status
def log_event(db: Path, run_id: str | None, candidate_id: str | None, kind: str, actor: str, payload: dict) -> str:
    eid = new_id("ev")
    with connect(db) as con:
        con.execute("INSERT INTO discovery_events VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [eid, run_id, candidate_id, now(), kind, actor, jdump(payload)])
    return eid


def set_status(db: Path, candidate_id: str, new: str, actor: str, reason: str = "") -> None:
    with connect(db) as con:
        r = con.execute("SELECT status, run_id FROM candidate_signals WHERE candidate_id = ?", [candidate_id]).fetchone()
        if r is None:
            raise ValueError(f"unknown candidate {candidate_id}")
        check_transition(r[0], new, actor)
        con.execute("UPDATE candidate_signals SET status = ?, retirement_reason = CASE WHEN ? = 'retired' THEN ? "
                    "ELSE retirement_reason END WHERE candidate_id = ?", [new, new, reason, candidate_id])
        con.execute("INSERT INTO discovery_events VALUES (?, ?, ?, ?, 'status_change', ?, ?)",
                    [new_id("ev"), r[1], candidate_id, now(), actor, jdump({"from": r[0], "to": new, "reason": reason})])


# ------------------------------------------------------------------ bulk writes (one transaction per generation)
def write_generation(db: Path, *, candidates: pd.DataFrame, trees: pd.DataFrame, evaluations: pd.DataFrame,
                     fingerprints: pd.DataFrame, mutations: pd.DataFrame, crossovers: pd.DataFrame,
                     archive: pd.DataFrame, events: pd.DataFrame, generation_row: dict, run_fields: dict,
                     rank_updates: dict[str, int] | None = None) -> None:
    with connect(db) as con:
        insert_df(con, "candidate_signals", candidates)
        insert_df(con, "expression_trees", trees)
        insert_df(con, "candidate_evaluations", evaluations)
        insert_df(con, "candidate_fingerprints", fingerprints)
        insert_df(con, "candidate_mutations", mutations)
        insert_df(con, "candidate_crossovers", crossovers)
        insert_df(con, "novelty_archive", archive)
        insert_df(con, "discovery_events", events)
        upsert_df(con, "candidate_generations", pd.DataFrame([generation_row]), ["run_id", "generation"])
        if rank_updates:
            rk = pd.DataFrame({"candidate_id": list(rank_updates), "pareto_rank": list(rank_updates.values())})
            con.register("_rk", rk)
            con.execute("UPDATE candidate_signals c SET pareto_rank = r.pareto_rank FROM _rk r "
                        "WHERE c.candidate_id = r.candidate_id")
            con.unregister("_rk")
        if run_fields:
            cols = ", ".join(f"{k} = ?" for k in run_fields)
            con.execute(f"UPDATE discovery_runs SET {cols} WHERE run_id = ?",
                        list(run_fields.values()) + [generation_row["run_id"]])


# ------------------------------------------------------------------ reads
def q(db: Path, sql: str, params: list | None = None) -> pd.DataFrame:
    with connect(db, read_only=True) as con:
        return con.execute(sql, params or []).df()


def load_prior_scored(db: Path, dataset_hash: str) -> dict[str, dict]:
    """signal_hash → stored objectives/fingerprint of the first scored candidate (real runs, same dataset)."""
    df = q(db, """SELECT c.candidate_id, c.signal_hash, c.predictive, c.stability, c.simplicity, c.independence,
                         c.novelty, c.oos_ic, c.oos_ic_t, c.ic_insample, c.incremental_oos_ic, c.net_top_quintile,
                         c.coverage, f.fingerprint_json, f.niche
                  FROM candidate_signals c JOIN candidate_fingerprints f USING (candidate_id)
                  WHERE f.dataset_hash = ? AND c.valid AND c.duplicate_of IS NULL AND NOT c.is_null
                  ORDER BY c.created_at""", [dataset_hash])
    out: dict[str, dict] = {}
    for r in df.to_dict("records"):
        out.setdefault(r["signal_hash"], r)
    return out


def load_archive(db: Path, dataset_hash: str) -> pd.DataFrame:
    return q(db, """SELECT a.*, f.fingerprint_json, c.complexity, c.formula, c.sexpr, c.horizon
                    FROM novelty_archive a JOIN candidate_fingerprints f USING (candidate_id)
                    JOIN candidate_signals c USING (candidate_id)
                    WHERE a.dataset_hash = ? AND NOT a.is_null ORDER BY a.inserted_at""", [dataset_hash])


def trial_counts(db: Path) -> dict:
    """Search-size accounting for multiple-testing corrections (real-data runs only)."""
    r = q(db, """SELECT COUNT(*) FILTER (WHERE c.valid AND c.duplicate_of IS NULL) AS scored,
                        COUNT(*) AS generated
                 FROM candidate_signals c WHERE NOT c.is_null""")
    d = q(db, """SELECT COALESCE(SUM(n_scored), 0) AS scored, COALESCE(SUM(n_generated), 0) AS generated
                 FROM deleted_discovery_runs WHERE NOT is_null""")
    from ai_research.experiment_ledger import trial_count
    hyp = trial_count(db)
    live, gone = int(r["scored"][0] or 0), int(d["scored"][0] or 0)
    # deleted runs are NOT counted (a deliberate choice: deleting a run removes it from the
    # search size); "sade_scored_deleted" is reported so the UI can say how many were dropped
    return {"sade_scored": live, "sade_scored_live": live, "sade_scored_deleted": gone,
            "sade_generated": int(r["generated"][0] or 0),
            "hypothesis_trials": hyp, "total": live + hyp}


def candidate(db: Path, candidate_id: str) -> dict | None:
    df = q(db, "SELECT * FROM candidate_signals WHERE candidate_id = ?", [candidate_id])
    return None if df.empty else df.iloc[0].to_dict()


def candidate_metrics(db: Path, candidate_id: str) -> dict:
    df = q(db, "SELECT metrics_json FROM candidate_evaluations WHERE candidate_id = ? ORDER BY created_at",
           [candidate_id])
    return json.loads(df["metrics_json"].iloc[-1]) if not df.empty else {}
