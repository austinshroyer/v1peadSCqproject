"""Randomised null experiments: does the search find "structure" where none exists?

Each null experiment runs the SAME discovery engine and configuration on a
dataset where predictive information has been destroyed (or, for the positive
control, planted). Comparing what the search "finds" under the null with what
it finds on real data tells you how impressive a real discovery really is –
this is the empirical answer to "how much of this is search luck?".

No construction is a universal null; each one breaks something different.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from stochastic_discovery.config import DiscoveryConfig
from stochastic_discovery.engine.discovery_engine import DiscoveryEngine
from stochastic_discovery.integration.dataset import Dataset, month_residuals
from stochastic_discovery.integration.synthetic import build_synthetic

NULL_KINDS = {
    "label_permutation": (
        "Forward returns are shuffled across events within each decision month.",
        "Destroys every signal–return link while keeping each month's return distribution. Also destroys genuine "
        "return structure (e.g. persistence of firm-level returns), so it is a strict null; does not preserve "
        "cross-sectional return correlation."),
    "block_shuffle": (
        "Forward returns are shuffled within calendar-quarter blocks.",
        "Coarser than monthly permutation: preserves return distributions per quarter but lets labels move across "
        "months inside a quarter, so month-level market effects are partly broken as well."),
    "circular_shift": (
        "The date-ordered label vector is rotated by a random offset of at least one year of observations.",
        "Preserves the time-series autocorrelation and clustering of labels; breaks contemporaneous alignment. "
        "Cross-sectional composition of the shifted labels no longer matches the events (different firms)."),
    "random_inputs": (
        "Every input variable is shuffled across events within each decision month (labels intact).",
        "Inputs become uninformative noise with realistic marginal distributions, but inter-variable correlations "
        "and each firm's event history are destroyed, so time-series operators act on pure noise."),
    "synthetic_null": (
        "Synthetic dataset with the same variable names and no predictive relationship.",
        "Synthetic distributions are simpler than real data (Gaussian/lognormal, no fat-tailed regimes)."),
    "synthetic_planted": (
        "POSITIVE CONTROL: synthetic dataset with R(t+20) = 0.3·(SUE × RelVolume) + ε embedded.",
        "Tests recovery power only; the planted effect is cleaner than anything expected in real markets."),
}


def _relabel(ds: Dataset, perm: np.ndarray, rows: np.ndarray, name: str) -> Dataset:
    labels = {}
    for h, y in ds.labels.items():
        y2 = y.copy()
        y2[rows] = y[rows][perm]
        labels[h] = y2
    resid = {h: month_residuals(labels[h], ds.refs["composite"], ds.month, ds.eval_mask) for h in labels}
    return ds.with_labels(labels, resid, name)


def null_dataset(ds: Dataset, kind: str, seed: int) -> Dataset:
    rng = np.random.default_rng(seed)
    if kind == "synthetic_null":
        return build_synthetic("null", seed=seed)
    if kind == "synthetic_planted":
        return build_synthetic("planted", seed=seed)
    rows = np.flatnonzero(ds.eval_mask)
    rows = rows[np.argsort(ds.dates[rows], kind="stable")]
    if kind in ("label_permutation", "block_shuffle"):
        key = ds.month[rows] if kind == "label_permutation" else ds.month[rows] // 3
        perm = np.arange(len(rows))
        for k in np.unique(key):
            ix = np.flatnonzero(key == k)
            perm[ix] = ix[rng.permutation(len(ix))]
        return _relabel(ds, perm, rows, f"{ds.name}|{kind}|{seed}")
    if kind == "circular_shift":
        per_year = max(1, int(len(rows) / max(1, len(np.unique(ds.year[rows])))))
        off = int(rng.integers(per_year, max(per_year + 1, len(rows) - per_year)))
        perm = (np.arange(len(rows)) + off) % len(rows)
        return _relabel(ds, perm, rows, f"{ds.name}|{kind}|{seed}")
    if kind == "random_inputs":
        V = {}
        for name, v in ds.ctx.variables.items():
            v2 = v.copy()
            for m in np.unique(ds.month):
                ix = np.flatnonzero(ds.month == m)
                v2[ix] = v[ix][rng.permutation(len(ix))]
            V[name] = v2
        return ds.with_variables(V, f"{ds.name}|{kind}|{seed}")
    raise ValueError(f"unknown null kind {kind}")


def summarize(summary, ds: Dataset, top_k: int = 5) -> dict:
    """Search-outcome statistics comparable between real and null runs."""
    from stochastic_discovery.validation.pipeline import validate
    from stochastic_discovery.expressions.parser import parse_expression
    hist = summary.history
    best = summary.best
    preds = np.array([b["predictive"] for b in best]) if best else np.array([])
    allp = np.array(summary.all_predictive or [h.get("best_predictive") or np.nan for h in hist], dtype=float)
    out = {"max_predictive": float(np.nanmax(allp)) if np.isfinite(allp).any() else None,
           "share_t_above_2": float(np.mean(allp > 2)) if len(allp) else None,
           "predictive_quantiles": {str(q): float(np.nanquantile(allp, q)) for q in (0.5, 0.9, 0.99)}
           if np.isfinite(allp).any() else {},
           "n_scored": summary.n_new_trials, "n_evaluated": summary.n_evaluated,
           "n_interesting": int(sum(h.get("n_interesting") or 0 for h in hist)),
           "top_predictive": preds.tolist()}
    fam = np.array(summary.all_predictive or [b["predictive"] for b in best])
    passed_stat = 0
    checked = []
    for b in best[:top_k]:
        e = parse_expression(b["sexpr"])
        st = validate(ds, e, family_t=fam, n_trials=max(summary.n_new_trials, 1), null_maxima=None, min_null_runs=0,
                      n_perm=100)
        core = all(st[k]["passed"] for k in ("integrity", "purged_walk_forward", "stability", "cost_stress",
                                             "incrementality"))
        mt = st["multiple_testing"]["checks"]
        ok = core and mt["bh"] and mt["bootstrap"] and mt["permutation"]
        passed_stat += ok
        checked.append({"sexpr": b["sexpr"], "predictive": b["predictive"], "passes_statistical_stages": bool(ok)})
    out["n_pass_statistical_validation"] = int(passed_stat)
    out["checked_top"] = checked
    return out


def run_null_experiment(ds: Dataset, kind: str, cfg: DiscoveryConfig, db: Path | None = None, seed: int = 0,
                        progress=None) -> dict:
    from stochastic_discovery.registry import store
    if kind not in NULL_KINDS:
        raise ValueError(f"unknown null kind {kind}")
    nds = null_dataset(ds, kind, seed)
    nds.meta = {**nds.meta, "dataset_hash": nds.fingerprint_hash(), "null_of": ds.meta.get("dataset_hash")}
    ncfg = replace(cfg, seed=cfg.seed + seed, seed_from_archive=False)
    eng = DiscoveryEngine(nds, ncfg, db, progress=progress, is_null=True, null_kind=kind)
    summ = eng.run()
    out = summarize(summ, nds)
    out.update({"kind": kind, "seed": seed, "run_id": summ.run_id, "real_dataset_hash": ds.meta.get("dataset_hash")})
    if db is not None:
        from core.database import connect
        desc, lim = NULL_KINDS[kind]
        with connect(db) as con:
            con.execute("INSERT INTO null_experiments VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        [store.new_id("null"), kind, summ.run_id, store.now(), desc, lim, ncfg.to_json(),
                         store.jdump(out)])
        from ai_research.experiment_ledger import record_experiment
        record_experiment(db, None, "sade_null", kind, {"run_id": summ.run_id, "seed": seed},
                          {k: v for k, v in out.items() if k != "checked_top"}, status="recorded")
    return out


def compare_real_vs_null(db: Path) -> dict:
    from stochastic_discovery.registry import store
    nulls = store.q(db, "SELECT kind, summary_json, created_at FROM null_experiments ORDER BY created_at")
    real = store.q(db, "SELECT run_id, summary_json FROM discovery_runs WHERE NOT is_null AND summary_json IS NOT NULL")
    real_max = []
    for s in real["summary_json"]:
        try:
            b = json.loads(s).get("best") or []
            if b:
                real_max.append(max(x["predictive"] for x in b))
        except Exception:
            pass
    return {"null": [dict(kind=k, **json.loads(s)) for k, s in zip(nulls["kind"], nulls["summary_json"])],
            "real_max_predictive": real_max}
