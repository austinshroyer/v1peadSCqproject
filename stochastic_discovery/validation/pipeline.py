"""Validation mode: rigorous, expensive tests for selected candidates.

All stages 1–8 use the DISCOVERY period only. The two-year holdout (stage 9)
is a separate, one-shot call that refuses to run unless every required
pre-holdout stage passed in the latest attempt, and refuses a second run.

  1 integrity          coverage ≥ 50 %, non-degenerate, finite
  2 preliminary        in-sample IC t ≥ 2 at the candidate's horizon
  3 purged walk-forward 5 chronological folds, direction fitted on purged +
                       embargoed earlier months; ≥ 3 of 4 test folds positive and OOS t ≥ 2
  4 stability          ≥ 60 % of years positive; no size tercile, vol regime or
                       trend regime with IC < −0.02; ≥ 50 % of sectors positive
  5 cost stress        OOS top-quintile return net of 2× estimated costs > 0;
                       with a database: augmented PEAD backtest profitable at 2× costs
  6 incrementality     max |ρ| with SUE/EAR/composite < 0.7 and Fama–MacBeth
                       (within-month ranks) t ≥ 2 for the candidate next to the composite
  7 deflated Sharpe    DSR ≥ 0.95 for the augmented backtest (database) deflated by
                       ALL screened trials; IC-stream DSR on synthetic data
  8 multiple testing   Benjamini–Hochberg (q = 10 %) over every scored candidate;
                       block-bootstrap 95 % CI of OOS IC > 0; within-month
                       permutation p < 0.05; beats the best candidate of every
                       null search (≥ ``min_null_runs`` null searches required)

A pass means "survived these tests on this data", never "will work". The
LLM has no write access to anything in this module.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from stochastic_discovery.evaluation.candidate_evaluator import EvalSettings, evaluate_candidate
from stochastic_discovery.evaluation.predictive_metrics import (label_ranks, month_rank, monthly_ic, overlap_factor,
                                                                pooled_corr, t_stat, view, walk_forward)
from stochastic_discovery.expressions.evaluator import evaluate
from stochastic_discovery.expressions.expression_tree import Expression
from stochastic_discovery.integration.dataset import Dataset
from stochastic_discovery.validation.stats import (block_bootstrap_ci, bh_threshold, bonferroni, by_threshold,
                                                   ic_deflated_sharpe, p_from_t, permutation_pvalue)

REQUIRED = ("integrity", "preliminary", "purged_walk_forward", "stability", "cost_stress", "incrementality",
            "deflated_sharpe", "multiple_testing")


@dataclass
class ValidationReport:
    candidate_id: str | None
    passed: bool
    stages: dict
    failed: list[str]
    attempt: int = 1


_SERIES_KEYS = ("aug_returns", "excess_returns")


def _pct(x) -> str:
    return f"{x:+.2%}" if x is not None and np.isfinite(x) else "n/a"


def validation_score(stages: dict) -> float:
    """Ranking score for validation-guided elitism: required stages passed (0–8) plus a tie-break in [0, 0.99)
    from the purged walk-forward OOS t, so passing more stages always beats a higher t."""
    passed = sum(1 for k in REQUIRED if stages.get(k, {}).get("passed"))
    t = stages.get("purged_walk_forward", {}).get("oos_t")
    tb = 0.5 + 0.5 * float(np.tanh(t / 4.0)) if t is not None and np.isfinite(t) else 0.0
    return passed + 0.99 * tb


def _stage(passed: bool, reason: str, **details) -> dict:
    return {"passed": bool(passed), "reason": reason, **details}


def validate(ds: Dataset, expr: Expression, *, family_t: np.ndarray | None = None, n_trials: int | None = None,
             null_maxima: list[float] | None = None, min_null_runs: int = 3, db: Path | None = None,
             strategy_cfg=None, fdr_q: float = 0.10, n_perm: int = 300, seed: int = 0,
             prior_aug_sharpes: list[float] | None = None, progress=None, persist_backtests: bool = True) -> dict:
    """Run stages 1–8. ``family_t`` = OOS IC t-stats of every scored candidate in the search family."""
    def prog(f):
        if progress:
            progress(f)

    st = EvalSettings(k_folds=4)
    stages: dict = {}
    h = expr.horizon
    res = evaluate_candidate(expr, ds, None, st)
    stages["integrity"] = _stage(res.valid, res.reason or "ok", coverage=res.coverage)
    if not res.valid:
        for k in REQUIRED[1:]:
            stages[k] = _stage(False, "not run: integrity failed")
        return stages
    m = res.metrics
    ov = overlap_factor(h)
    stages["preliminary"] = _stage(np.isfinite(m["ic_insample_t"]) and abs(m["ic_insample_t"]) >= 2.0,
                                   f"in-sample IC t = {m['ic_insample_t']:.2f} (need |t| ≥ 2)",
                                   ic=m["ic_insample"], t=m["ic_insample_t"], horizon=h)
    prog(0.1)

    # ---- 3. purged walk-forward (5 folds)
    v = view(ds, h)
    x = evaluate(expr, ds.ctx, None)
    xs = x[v.idx]
    rx = month_rank(xs, v.g)
    ry, rres = label_ranks(xs, v)
    M = len(v.months)
    ic = monthly_ic(rx, ry, v.g, M)
    signed, dirm, folds = walk_forward(ic, v.first_day, v.max_end, 5, ds.embargo_days)
    oos_t = t_stat(signed, ov)
    npos = sum(1 for f in folds if f["oos_ic"] > 0)
    stages["purged_walk_forward"] = _stage(len(folds) >= 3 and npos >= 3 and np.isfinite(oos_t) and oos_t >= 2.0,
                                           f"{npos}/{len(folds)} folds positive, OOS t = {oos_t:.2f}",
                                           folds=folds, oos_ic=float(np.nanmean(signed)) if folds else None,
                                           oos_t=oos_t, embargo_days=ds.embargo_days,
                                           purge="months whose labels end within the embargo of the test start "
                                                 "are removed from training")
    prog(0.2)

    # ---- 4. stability
    d = m["direction"]
    sx = rx if d > 0 else 1 - rx
    sry = np.where(np.isfinite(xs), ry, np.nan)
    yr = m["year_positive_share"]
    sub = {"size": m["ic_by_size"], "regime": m["ic_by_regime"]}
    worst = min([vv for vv in list(m["ic_by_size"].values()) + list(m["ic_by_regime"].values())
                 if vv is not None and np.isfinite(vv)] or [0.0])
    sec = [pooled_corr(sx, sry, v.sector == s, min_n=50) for s in np.unique(v.sector)]
    sec = [c for c in sec if np.isfinite(c)]
    sec_pos = float(np.mean([c > 0 for c in sec])) if sec else float("nan")
    ok = yr >= 0.6 and worst >= -0.02 and (not sec or sec_pos >= 0.5)
    stages["stability"] = _stage(ok, f"years positive {yr:.0%}, worst subgroup IC {worst:+.3f}, "
                                     f"sectors positive {sec_pos:.0%}" if sec else
                                     f"years positive {yr:.0%}, worst subgroup IC {worst:+.3f}",
                                 ic_by_year=m["ic_by_year"], subgroups=sub, sector_ics=sec)
    prog(0.3)

    # ---- 5. cost stress (OOS top quintile) [+ backtests]
    drow = dirm[v.g]
    srx = np.where(drow > 0, rx, np.where(drow < 0, 1 - rx, np.nan))
    top = srx > 0.8
    cs = {f"{k}x": float(np.nanmean((v.y - k * v.cost)[top])) if top.any() else float("nan") for k in (1, 2, 3)}
    ok = np.isfinite(cs["2x"]) and cs["2x"] > 0
    details = {"net_top_quintile": cs, "mean_round_trip_cost": float(np.nanmean(v.cost[top])) if top.any() else None}
    bt = None
    if db is not None:
        from stochastic_discovery.integration.backtest_adapter import augmented_backtests
        from core.signals import load_calendar
        cfg = strategy_cfg
        cal = load_calendar(db, (cfg.ear_benchmark if cfg else "IWM"))
        start = pd.Timestamp(int(ds.dates[ds.eval_mask].min()), unit="D")
        hold = pd.Timestamp(int(ds.holdout_start), unit="D")
        end = cal.offset(hold, -((cfg.holding_days if cfg else 60) + 5))
        bt = augmented_backtests(db, ds, expr, d, start, end, cfg, persist_name=(f"S-ADE {expr.key()[:60]} (dev)"
                                                                         if persist_backtests else None))
        details["backtest"] = {k: vv for k, vv in bt.items() if k not in _SERIES_KEYS}
        # judged on what the candidate ADDS at doubled costs, not on whether the
        # base strategy happens to be profitable over this period
        imp = bt.get("improvement_2x", float("nan"))
        ok = ok and np.isfinite(imp) and imp > 0
    stages["cost_stress"] = _stage(ok, f"net top-quintile return at 2× costs {cs['2x']:+.4f}"
                                   + (f"; at 2× costs the candidate adds {_pct(bt.get('improvement_2x'))} total return "
                                      f"(augmented {_pct(bt['aug_2x']['total_return'])} vs base "
                                      f"{_pct(bt['base_2x']['total_return'])})" if bt else ""), **details)
    prog(0.6)

    # ---- 6. correlation & incrementality (Fama–MacBeth on within-month ranks)
    corr = m["corr_existing"]
    maxc = max(abs(corr.get(k, 0) or 0) for k in ("SUE", "EAR", "composite"))
    comp_r = month_rank(ds.refs["composite"][v.idx], v.g)
    coefs = []
    for k in range(M):
        r = np.flatnonzero((v.g == k) & np.isfinite(sx) & np.isfinite(comp_r) & np.isfinite(ry))
        if len(r) < 8:
            continue
        X = np.column_stack([np.ones(len(r)), comp_r[r] - comp_r[r].mean(), sx[r] - sx[r].mean()])
        b, *_ = np.linalg.lstsq(X, ry[r], rcond=None)
        coefs.append(b[2])
    c = np.array(coefs)
    fm_t = t_stat(c, ov) if len(c) >= 6 else float("nan")
    inc_t = m.get("incremental_oos_t", float("nan"))
    ok = maxc < 0.7 and np.isfinite(fm_t) and fm_t >= 2.0
    stages["incrementality"] = _stage(ok, f"max |ρ| with SUE/EAR/composite {maxc:.2f}, Fama–MacBeth t {fm_t:.2f}",
                                      correlations=corr, fm_months=int(len(c)), fm_t_overlap_adj=fm_t,
                                      incremental_oos_ic=m.get("incremental_oos_ic"), incremental_oos_t=inc_t)
    prog(0.7)

    # ---- 7. deflated Sharpe
    n_tr = int(n_trials if n_trials is not None else (len(family_t) if family_t is not None else 1))
    if bt is not None:
        from backtesting.validation import deflated_sharpe
        dsr = deflated_sharpe(bt["excess_returns"], n_tr, prior_aug_sharpes or None)
        basis = "candidate's excess daily returns (augmented − base PEAD backtest)"
    else:
        dsr = ic_deflated_sharpe(signed, n_tr, family_t)
        basis = "monthly OOS IC stream (no backtest available)"
    val = dsr.get("dsr", float("nan"))
    note = dsr.get("note") if not np.isfinite(val) else None
    stages["deflated_sharpe"] = _stage(np.isfinite(val) and val >= 0.95, f"DSR {val:.3f} with {n_tr:,} trials "
                                       f"({basis})" + (f" – {note}" if note else ""), **dsr, basis=basis)
    prog(0.8)

    # ---- 8. multiple testing & null calibration
    p = p_from_t(oos_t)
    fam = np.array([p_from_t(t) for t in (family_t if family_t is not None else [])] + [p])
    thr_bh, thr_by = bh_threshold(fam, fdr_q), by_threshold(fam, fdr_q)
    block = int(np.ceil(h / 21)) + 1
    mu, lo, hi = block_bootstrap_ci(signed, block, seed=seed)
    obs, p_perm = permutation_pvalue(xs, ry, v.g, M, np.where(dirm == 0, d, dirm), n_perm, seed)
    nm = [x_ for x_ in (null_maxima or []) if x_ is not None and np.isfinite(x_)]
    null_ok = len(nm) >= min_null_runs and oos_t > max(nm, default=-np.inf)
    checks = {"bh": p <= thr_bh and thr_bh > 0, "bootstrap": np.isfinite(lo) and lo > 0, "permutation": p_perm < 0.05,
              "null_calibration": null_ok}
    reason = ", ".join(f"{k} {'✓' if vv else '✗'}" for k, vv in checks.items())
    if len(nm) < min_null_runs:
        reason += f" (only {len(nm)} null searches – run at least {min_null_runs})"
    stages["multiple_testing"] = _stage(all(checks.values()), reason, p_value=p, family_size=int(len(fam)),
                                        bh_threshold=thr_bh, by_threshold=thr_by, by_pass=p <= thr_by and thr_by > 0,
                                        bonferroni_p=bonferroni(p, len(fam)), bootstrap_mean=mu, bootstrap_ci=[lo, hi],
                                        bootstrap_block_months=block, permutation_p=p_perm, permutation_obs=obs,
                                        null_maxima=nm, checks=checks)
    prog(1.0)
    return stages


def holdout_test(ds: Dataset, expr: Expression, direction: float, db: Path | None = None, strategy_cfg=None) -> dict:
    """The one-shot untouched-holdout evaluation (direction fixed from the discovery period)."""
    h = expr.horizon
    v = view(ds, h, "holdout")
    if len(v.idx) < 30:
        return _stage(False, "holdout has fewer than 30 labelled observations", n=int(len(v.idx)))
    x = evaluate(expr, ds.ctx, None)[v.idx]
    rx = month_rank(x, v.g)
    ry, _ = label_ranks(x, v)
    ic = direction * monthly_ic(rx, ry, v.g, len(v.months))
    mean_ic = float(np.nanmean(ic)) if np.isfinite(ic).any() else float("nan")
    t = t_stat(ic, overlap_factor(h))
    ok = np.isfinite(mean_ic) and mean_ic > 0
    details = {"holdout_start": str(pd.Timestamp(int(ds.holdout_start), unit="D").date()), "n": int(len(v.idx)),
               "months": int(np.isfinite(ic).sum()), "ic": mean_ic, "t": t}
    if db is not None:
        from stochastic_discovery.integration.backtest_adapter import augmented_backtests
        from core.signals import load_calendar
        cal = load_calendar(db, strategy_cfg.ear_benchmark if strategy_cfg else "IWM")
        end = cal.sessions[cal.n_historical - 1]
        bt = augmented_backtests(db, ds, expr, direction, pd.Timestamp(int(ds.holdout_start), unit="D"), end,
                                 strategy_cfg, cost_multipliers=(1.0,), persist_name=f"S-ADE {expr.key()[:60]} (holdout)")
        details["backtest"] = {k: vv for k, vv in bt.items() if k not in _SERIES_KEYS}
        ok = ok and (bt["aug_1x"]["sharpe"] or -9) >= (bt["base"]["sharpe"] or -9)
    return _stage(ok, f"holdout IC {mean_ic:+.4f} (t {t:.2f})" + (" and augmented Sharpe ≥ base" if db else ""),
                  **details)


# ---------------------------------------------------------------------- registry-integrated workflow
def validate_candidate(db: Path, candidate_id: str, ds: Dataset, actor: str = "user", strategy_cfg=None,
                       min_null_runs: int = 3, progress=None) -> ValidationReport:
    from ai_research.experiment_ledger import record_experiment
    from stochastic_discovery.expressions.parser import parse_expression
    from stochastic_discovery.registry import store
    c = store.candidate(db, candidate_id)
    if c is None:
        raise ValueError("unknown candidate")
    if c["status"] in ("retired", "paper_trading", "approved_for_live_consideration"):
        raise PermissionError(f"candidate is '{c['status']}' – validation not allowed")
    expr = parse_expression(c["sexpr"], int(c["horizon"]))
    if c["status"] != "under_validation":
        store.set_status(db, candidate_id, "under_validation", actor, "validation started")
    fam = store.q(db, """SELECT predictive FROM candidate_signals WHERE valid AND duplicate_of IS NULL
                         AND NOT is_null AND candidate_id <> ?""", [candidate_id])["predictive"].to_numpy(dtype=float)
    trials = store.trial_counts(db)
    nulls = store.q(db, "SELECT summary_json FROM null_experiments WHERE kind <> 'synthetic_planted'")
    nm = [json.loads(s).get("max_predictive") for s in nulls["summary_json"]]
    prev = store.q(db, "SELECT details_json FROM validation_results WHERE stage = 'cost_stress'")
    prior_sh = []
    for s in prev["details_json"]:
        try:
            # Sharpe of earlier candidates' EXCESS returns (records from before this
            # basis existed carry only absolute Sharpes and are not comparable)
            v = json.loads(s).get("backtest", {}).get("excess_sharpe")
            if v is not None:
                prior_sh.append(float(v))
        except Exception:
            pass
    stages = validate(ds, expr, family_t=fam, n_trials=max(trials["total"], 1), null_maxima=nm,
                      min_null_runs=min_null_runs, db=db, strategy_cfg=strategy_cfg, prior_aug_sharpes=prior_sh,
                      progress=progress)
    run = store.get_run(db, c["run_id"]) if c.get("run_id") else None
    try:
        run_cfg = json.loads(run["config_json"]) if run and run.get("config_json") else {}
    except Exception:
        run_cfg = {}
    if run_cfg.get("validation_selection"):
        # informational, not required: flags that these stages took part in selecting the candidate
        stages["selection_bias"] = _stage(
            False, "this candidate's run used validation-guided elitism, so stages 1–8 helped select it and "
                   "passing them is weaker evidence than usual; the one-shot holdout is the unbiased test",
            run_id=c["run_id"], vs_candidates=run_cfg.get("vs_candidates"), vs_elites=run_cfg.get("vs_elites"))
    attempt = int(store.q(db, "SELECT COALESCE(MAX(attempt), 0) AS a FROM validation_results WHERE candidate_id = ?",
                          [candidate_id])["a"][0]) + 1
    failed = [k for k in REQUIRED if not stages.get(k, {}).get("passed")]
    passed = not failed
    eid = record_experiment(db, None, "sade_validation", expr.key(),
                            {"candidate_id": candidate_id, "attempt": attempt, "trials": trials},
                            {"passed_pre_holdout": passed, "failed_stages": failed},
                            {k: {kk: vv for kk, vv in s.items() if kk in ("passed", "reason")} for k, s in stages.items()},
                            "passed_pre_holdout" if passed else "failed")
    rows = [{"validation_id": f"val_{candidate_id}_{attempt}_{k}", "candidate_id": candidate_id, "attempt": attempt,
             "stage": k, "passed": bool(s.get("passed")), "required": k in REQUIRED, "reason": s.get("reason"),
             "details_json": store.jdump(s), "experiment_id": eid, "created_at": store.now()}
            for k, s in stages.items()]
    from core.database import connect, insert_df
    with connect(db) as con:
        insert_df(con, "validation_results", pd.DataFrame(rows))
    if not passed:
        store.set_status(db, candidate_id, "validation_failed", "system", "failed: " + ", ".join(failed))
    else:
        store.log_event(db, c["run_id"], candidate_id, "holdout_unlocked", "system", {"attempt": attempt})
    return ValidationReport(candidate_id, passed, stages, failed, attempt)


def run_holdout(db: Path, candidate_id: str, ds: Dataset, actor: str, strategy_cfg=None) -> dict:
    from ai_research.experiment_ledger import record_experiment
    from stochastic_discovery.expressions.parser import parse_expression
    from stochastic_discovery.registry import store
    c = store.candidate(db, candidate_id)
    if c is None:
        raise ValueError("unknown candidate")
    vr = store.q(db, "SELECT attempt, stage, passed, required FROM validation_results WHERE candidate_id = ?",
                 [candidate_id])
    if (vr["stage"] == "holdout").any():
        raise PermissionError("Holdout already used for this candidate – it is one-shot by design.")
    if vr.empty:
        raise PermissionError("Holdout is locked: run the validation stages first.")
    last = vr[vr["attempt"] == vr["attempt"].max()]
    if not last[last["required"]]["passed"].all() or c["status"] != "under_validation":
        raise PermissionError("Holdout is locked: the latest validation attempt did not pass every required stage.")
    if (actor or "").strip().lower() in ("", "system", "engine", "llm"):
        raise PermissionError("Running the holdout must be authorised by a named person.")
    expr = parse_expression(c["sexpr"], int(c["horizon"]))
    m = store.candidate_metrics(db, candidate_id)
    direction = float(m.get("direction", 1.0) or 1.0)
    res = holdout_test(ds, expr, direction, db, strategy_cfg)
    attempt = int(last["attempt"].iloc[0])
    eid = record_experiment(db, None, "sade_holdout", expr.key(), {"candidate_id": candidate_id, "authorised_by": actor},
                            {k: v for k, v in res.items() if k != "backtest"}, {"passed": res["passed"]},
                            "passed_validation" if res["passed"] else "failed")
    from core.database import connect, insert_df
    with connect(db) as con:
        insert_df(con, "validation_results", pd.DataFrame([{
            "validation_id": f"val_{candidate_id}_{attempt}_holdout", "candidate_id": candidate_id,
            "attempt": attempt, "stage": "holdout", "passed": bool(res["passed"]), "required": True,
            "reason": res["reason"], "details_json": store.jdump(res), "experiment_id": eid,
            "created_at": store.now()}]))
    store.set_status(db, candidate_id, "validation_passed" if res["passed"] else "validation_failed", "system",
                     f"holdout authorised by {actor}: {res['reason']}")
    return res
