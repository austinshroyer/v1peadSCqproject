"""Deleting a discovery run (its candidates and everything recorded about them).

A deleted run no longer counts toward multiple-testing corrections: its
candidates leave ``store.trial_counts()`` (Deflated Sharpe trials), the
Benjamini–Hochberg family and the Deflated Sharpe's prior Sharpes. This is a
deliberate choice by the project owner – so that deleting large batches of
near-identical formulas stops inflating the search size – and it means that
deleting runs makes later validation easier. The run's audit record stays in
``deleted_discovery_runs`` (actor, reason, n_scored, the deleted candidates'
t-stats and excess Sharpes), and ``deleted_family_t`` /
``deleted_excess_sharpes`` can restore them if that choice is reversed.

``null_experiments`` rows are kept, so deleting a null run cannot remove an
inconvenient null maximum. The hash-chained experiment ledger is append-only
and is not touched; the deletion itself is logged in ``discovery_events``.

Refused when the run is still active, when any of its candidates has used the
one-shot holdout (deleting it would let the same formula be rediscovered and
tested on the holdout again), when a candidate is in paper trading or approved
for live consideration, or when no named person is given.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from core.database import connect
from stochastic_discovery.registry import store

ACTIVE = ("running", "paused", "queued", "building dataset")
PROTECTED = ("paper_trading", "approved_for_live_consideration")
_CAND_TABLES = ("expression_trees", "candidate_fingerprints", "candidate_evaluations", "validation_results")


class DeletionError(PermissionError):
    pass


def deleted_family_t(db: Path) -> list[float]:
    df = store.q(db, "SELECT family_t_json FROM deleted_discovery_runs WHERE NOT is_null")
    return [float(x) for s in df["family_t_json"] for x in json.loads(s or "[]") if x is not None]


def deleted_excess_sharpes(db: Path) -> list[float]:
    df = store.q(db, "SELECT excess_sharpes_json FROM deleted_discovery_runs")
    return [float(x) for s in df["excess_sharpes_json"] for x in json.loads(s or "[]") if x is not None]


def preview(db: Path, run_id: str) -> dict:
    """What deleting ``run_id`` would remove, and anything that blocks it."""
    run = store.q(db, "SELECT * FROM discovery_runs WHERE run_id = ?", [run_id])
    if run.empty:
        return {"run_id": run_id, "exists": False, "blockers": ["unknown run"]}
    r = run.iloc[0]
    c = store.q(db, """SELECT COUNT(*) AS generated,
                              COUNT(*) FILTER (WHERE valid AND duplicate_of IS NULL) AS scored,
                              COUNT(*) FILTER (WHERE status IN ('validation_passed', 'validation_failed',
                                                                'under_validation')) AS validated
                       FROM candidate_signals WHERE run_id = ?""", [run_id]).iloc[0]
    holdout = store.q(db, """SELECT DISTINCT v.candidate_id FROM validation_results v
                             JOIN candidate_signals c USING (candidate_id)
                             WHERE c.run_id = ? AND v.stage = 'holdout'""", [run_id])["candidate_id"].tolist()
    ph = ", ".join("?" * len(PROTECTED))
    prot = store.q(db, f"SELECT candidate_id, status FROM candidate_signals WHERE run_id = ? AND status IN ({ph})",
                   [run_id, *PROTECTED])
    blockers = []
    if r["status"] in ACTIVE:
        blockers.append(f"the run is {r['status']} – terminate it first")
    if holdout:
        blockers.append(f"{len(holdout)} candidate(s) have used the one-shot holdout – retire them instead")
    if not prot.empty:
        blockers.append(f"{len(prot)} candidate(s) are in paper trading or approved – retire them first")
    return {"run_id": run_id, "exists": True, "is_null": bool(r["is_null"]), "mode": r["mode"], "status": r["status"],
            "started_at": str(r["started_at"]), "n_generated": int(c["generated"] or 0),
            "n_scored": int(c["scored"] or 0), "n_validated": int(c["validated"] or 0),
            "holdout_candidates": holdout, "protected_candidates": prot["candidate_id"].tolist(),
            "blockers": blockers}


def delete_run(db: Path, run_id: str, actor: str, reason: str = "") -> dict:
    """Delete one run's candidates and records in a single transaction; returns rows removed per table."""
    if (actor or "").strip().lower() in ("", "system", "engine", "llm", "user", "cli"):
        raise DeletionError("Deleting a run must be authorised by a named person.")
    pv = preview(db, run_id)
    if pv["blockers"]:
        raise DeletionError("Cannot delete run: " + "; ".join(pv["blockers"]))
    run = store.q(db, "SELECT * FROM discovery_runs WHERE run_id = ?", [run_id]).iloc[0]
    fam = store.q(db, """SELECT predictive FROM candidate_signals
                         WHERE run_id = ? AND valid AND duplicate_of IS NULL AND NOT is_null""", [run_id])
    fam_t = [float(x) for x in fam["predictive"] if x is not None and np.isfinite(x)]
    vr = store.q(db, """SELECT v.details_json FROM validation_results v JOIN candidate_signals c USING (candidate_id)
                        WHERE c.run_id = ? AND v.stage = 'cost_stress'""", [run_id])
    sh = []
    for s in vr["details_json"]:
        try:
            v = json.loads(s).get("backtest", {}).get("excess_sharpe")
            if v is not None and np.isfinite(v):
                sh.append(float(v))
        except Exception:
            pass
    sub = "SELECT candidate_id FROM candidate_signals WHERE run_id = ?"
    removed: dict[str, int] = {}
    with connect(db) as con:
        con.execute("BEGIN TRANSACTION")
        try:
            def run_del(sql, params, key):
                removed[key] = removed.get(key, 0) + int(con.execute(sql, params).fetchone()[0])
            for t in _CAND_TABLES:
                run_del(f"SELECT COUNT(*) FROM {t} WHERE candidate_id IN ({sub})", [run_id], t)
                con.execute(f"DELETE FROM {t} WHERE candidate_id IN ({sub})", [run_id])
            run_del(f"SELECT COUNT(*) FROM novelty_archive WHERE run_id = ? OR candidate_id IN ({sub})",
                    [run_id, run_id], "novelty_archive")
            con.execute(f"DELETE FROM novelty_archive WHERE run_id = ? OR candidate_id IN ({sub})", [run_id, run_id])
            for t in ("candidate_mutations", "candidate_crossovers", "candidate_generations", "candidate_signals"):
                run_del(f"SELECT COUNT(*) FROM {t} WHERE run_id = ?", [run_id], t)
                con.execute(f"DELETE FROM {t} WHERE run_id = ?", [run_id])
            con.execute("DELETE FROM discovery_runs WHERE run_id = ?", [run_id])
            removed["discovery_runs"] = 1
            con.execute("INSERT INTO deleted_discovery_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [run_id, store.now(), actor.strip(), reason, bool(run["is_null"]), run["null_kind"],
                         run["mode"], run["dataset_hash"], run["started_at"], pv["n_generated"], pv["n_scored"],
                         store.jdump(fam_t), store.jdump(sh), store.jdump(removed)])
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
    store.log_event(db, run_id, None, "run_deleted", actor.strip(),
                    {"reason": reason, "removed": removed, "n_scored_dropped_from_trials": pv["n_scored"]})
    return removed
