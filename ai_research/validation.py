"""Candidate-signal validation pipeline (skeptical by construction).

Stages (all on the DEVELOPMENT period; the final two years are a locked holdout):

1. Purged walk-forward CV – 5 chronological folds; each test fold is scored
   using a model fitted only on earlier folds whose label windows end before
   the test fold starts (purge) plus a 5-session embargo. Score = rank IC of
   the feature with forward 60-session benchmark-excess returns, and the IC of
   the feature with the residual of returns on the PEAD composite (incremental).
2. Embargo – recorded (5 sessions) in the result.
3. Trial count – total ledger trials so far (multiple-testing context).
4. Deflated Sharpe – of the augmented strategy (composite + feature) backtest,
   deflated by the number of trials.
5. 2× cost stress – augmented strategy must be profitable at 2× costs.
6. Incrementality – Fama-MacBeth monthly regressions of excess return on
   z(composite) and z(feature); feature t-stat ≥ 2 with the expected sign.
7. Correlation – |Spearman ρ| with SUE, EAR and composite < 0.7.
8. Holdout – only unlocked when 1–7 pass; can be run exactly once per
   hypothesis; recorded in the ledger.

Approximations (shown in the UI): Fama-MacBeth t-stats are not Newey-West
adjusted for overlapping 60-day labels (an overlap-adjusted t is reported as
t / sqrt(overlap factor)); the DSR's cross-trial variance falls back to the
estimator variance when < 2 trials exist.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ai_research.experiment_ledger import load_ledger, record_experiment, trial_count
from ai_research.features import FeatureContext, compute_feature
from ai_research.hypotheses import get_hypothesis, transition
from backtesting.engine import BacktestEngine, data_caveats
from backtesting.validation import deflated_sharpe
from config.settings import StrategyConfig
from core.database import connect
from core.logging_utils import get_logger
from core.signals import build_signals, compute_event_base, load_calendar, standardize

log = get_logger(__name__)
EMBARGO_SESSIONS = 5
HOLDOUT_YEARS = 2


def forward_labels(db_path: Path, events: pd.DataFrame, cal, horizon: int = 60) -> pd.DataFrame:
    """Forward benchmark-excess total return from the entry open to the close `horizon` sessions later."""
    ev = events[["event_id", "ticker", "entry_date"]].dropna().copy()
    ev["entry_date"] = pd.to_datetime(ev["entry_date"])
    ev["exit_date"] = [cal.offset(d, horizon) for d in ev["entry_date"]]
    ev = ev.dropna(subset=["exit_date"])
    ev = ev[ev["exit_date"] <= cal.sessions[cal.n_historical - 1]]
    with connect(db_path, read_only=True) as con:
        con.register("_e", ev)
        df = con.execute("""
            SELECT e.event_id, e.exit_date AS label_end,
                   a.open * a.adj_factor AS p_in, b.adj_close AS p_out
            FROM _e e
            LEFT JOIN price_features a ON a.ticker = e.ticker AND a.date = CAST(e.entry_date AS DATE)
            LEFT JOIN price_features b ON b.ticker = e.ticker AND b.date = CAST(e.exit_date AS DATE)
        """).df()
        bench = con.execute("SELECT date, adj_close FROM benchmark_prices WHERE ticker = 'IWM'").df()
        con.unregister("_e")
    bench["date"] = pd.to_datetime(bench["date"])
    b = bench.set_index("date")["adj_close"]
    df = df.merge(ev[["event_id", "entry_date"]], on="event_id")
    prev = [cal.prev_session(d) for d in df["entry_date"]]
    b_in = pd.Series([b.get(p, np.nan) for p in prev])
    b_out = pd.Series([b.get(pd.Timestamp(d), np.nan) for d in df["label_end"]])
    df["fwd_ret"] = df["p_out"] / df["p_in"] - 1
    df["fwd_excess"] = df["fwd_ret"] - (b_out.values / b_in.values - 1)
    df["label_end"] = pd.to_datetime(df["label_end"])
    return df[["event_id", "label_end", "fwd_ret", "fwd_excess"]]


def _spearman(a: pd.Series, b: pd.Series) -> float:
    m = pd.concat([a, b], axis=1).dropna()
    if len(m) < 20:
        return float("nan")
    return float(stats.spearmanr(m.iloc[:, 0], m.iloc[:, 1]).statistic)


def _z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std(ddof=1) if s.std(ddof=1) > 0 else s * 0


@dataclass
class ValidationOutcome:
    experiment_id: str
    passed: bool
    stages: dict
    status: str


def build_dataset(db_path: Path, cfg: StrategyConfig, feature_key: str) -> tuple[pd.DataFrame, object]:
    cal = load_calendar(db_path, cfg.ear_benchmark)
    sig = build_signals(db_path, cfg, cal)
    ctx = FeatureContext(db_path, sig)
    feat = compute_feature(ctx, feature_key)
    labels = forward_labels(db_path, sig[sig["qualifies"]], cal, cfg.holding_days)
    df = sig[sig["qualifies"]].merge(labels, on="event_id", how="inner")
    df["feature"] = df["event_id"].map(feat)
    df = df.dropna(subset=["fwd_excess"])
    return df, cal


def validate_hypothesis(db_path: Path, hypothesis_id: str, cfg: StrategyConfig | None = None,
                        feature_weight: float = 0.5, progress_cb=None) -> ValidationOutcome:
    cfg = cfg or StrategyConfig()
    h = get_hypothesis(db_path, hypothesis_id)
    if h is None:
        raise ValueError("unknown hypothesis")
    if not h["implementable"]:
        raise ValueError(f"Hypothesis is not implementable with available data: {h['implementation_note']}")
    if h["status"] in ("proposed", "in_development", "failed"):
        transition(db_path, hypothesis_id, "testing", "system", "validation started")
    sign = 1.0 if (h["expected_direction"] or "positive").startswith("pos") else -1.0
    df, cal = build_dataset(db_path, cfg, h["feature_key"])
    stages: dict = {"approximations": [
        "Fama-MacBeth t-stat not Newey-West adjusted; overlap-adjusted t reported",
        "Label = 60-session benchmark-excess return from entry open (ignores early pre-earnings exits)",
    ]}
    cov = float(df["feature"].notna().mean()) if len(df) else 0.0
    stages["coverage"] = {"events": int(len(df)), "feature_coverage": cov}
    if len(df) < 100 or df["feature"].notna().sum() < 60:
        stages["error"] = "insufficient data for validation (need ≥ 100 labelled events and ≥ 60 with the feature)"
        eid = record_experiment(db_path, hypothesis_id, "validation", h["formula"], {"feature_key": h["feature_key"]},
                                {}, stages, "failed", notes="insufficient data")
        transition(db_path, hypothesis_id, "failed", "system", "insufficient data")
        return ValidationOutcome(eid, False, stages, "failed")

    # ---- holdout split -------------------------------------------------------
    last = df["observable_date"].max()
    holdout_start = last - pd.DateOffset(years=HOLDOUT_YEARS)
    dev = df[df["label_end"] < holdout_start].copy()
    stages["holdout"] = {"holdout_start": str(holdout_start.date()), "dev_events": int(len(dev)),
                         "holdout_events": int((df["observable_date"] >= holdout_start).sum()), "locked": True}
    dev = dev.sort_values("observable_date")
    dev["feat_s"] = sign * dev["feature"]

    # ---- 1. purged walk-forward CV --------------------------------------------
    folds = np.array_split(np.arange(len(dev)), 5)
    fold_rows = []
    for k in range(1, 5):
        test = dev.iloc[folds[k]]
        t_start = test["observable_date"].min()
        emb = cal.offset(t_start, -EMBARGO_SESSIONS)
        train = dev.iloc[np.concatenate(folds[:k])]
        train = train[train["label_end"] < emb]  # purge overlapping labels + embargo
        tr = train.dropna(subset=["composite"])
        if len(tr) > 30:
            beta = np.polyfit(tr["composite"], tr["fwd_excess"], 1)
            resid = test["fwd_excess"] - np.polyval(beta, test["composite"])
        else:
            resid = test["fwd_excess"] - test["fwd_excess"].mean()
        fold_rows.append({"fold": k, "test_start": str(t_start.date()), "n_train": int(len(train)),
                          "n_test": int(len(test)), "ic": _spearman(test["feat_s"], test["fwd_excess"]),
                          "incremental_ic": _spearman(test["feat_s"], resid)})
    ics = [r["ic"] for r in fold_rows if np.isfinite(r["ic"])]
    incs = [r["incremental_ic"] for r in fold_rows if np.isfinite(r["incremental_ic"])]
    mean_ic = float(np.mean(ics)) if ics else float("nan")
    mean_inc = float(np.mean(incs)) if incs else float("nan")
    stages["purged_cv"] = {"folds": fold_rows, "mean_ic": mean_ic, "mean_incremental_ic": mean_inc,
                           "passed": bool(np.isfinite(mean_inc) and mean_inc > 0 and
                                          sum(1 for x in incs if x > 0) >= 3)}
    stages["embargo_sessions"] = EMBARGO_SESSIONS
    if progress_cb:
        progress_cb(0.25)

    # ---- 3. trials ----------------------------------------------------------
    n_trials = trial_count(db_path) + 1
    stages["trials"] = {"total_trials_including_this": n_trials,
                        "hypothesis_trials": trial_count(db_path, hypothesis_id) + 1}

    # ---- 6. incrementality (Fama-MacBeth) ------------------------------------
    dev["month"] = dev["observable_date"].dt.to_period("M")
    coefs = []
    for _, g in dev.dropna(subset=["feat_s", "composite"]).groupby("month"):
        if len(g) < 8:
            continue
        X = np.column_stack([np.ones(len(g)), _z(g["composite"]), _z(g["feat_s"])])
        try:
            b, *_ = np.linalg.lstsq(X, g["fwd_excess"].to_numpy(), rcond=None)
            coefs.append(b[2])
        except np.linalg.LinAlgError:
            continue
    if len(coefs) >= 6:
        c = np.array(coefs)
        t = float(c.mean() / (c.std(ddof=1) / np.sqrt(len(c)))) if c.std(ddof=1) > 0 else float("nan")
        t_adj = t / np.sqrt(3.0)  # ~3 overlapping monthly cohorts per 60-session label
    else:
        t = t_adj = float("nan")
    stages["incrementality"] = {"fm_months": len(coefs), "mean_coef": float(np.mean(coefs)) if coefs else None,
                                "t_stat": t, "t_stat_overlap_adj": t_adj,
                                "passed": bool(np.isfinite(t_adj) and t_adj >= 2.0)}

    # ---- 7. correlation ------------------------------------------------------
    corr = {k2: _spearman(dev["feature"], dev[k2]) for k2 in ("sue", "ear", "composite")}
    stages["correlation"] = {**corr, "passed": all((not np.isfinite(v)) or abs(v) < 0.7 for v in corr.values())}
    if progress_cb:
        progress_cb(0.45)

    # ---- 4/5. augmented strategy backtests (dev period only) ----------------
    base = compute_event_base(db_path, cfg, cal)
    ctx = FeatureContext(db_path, build_signals(db_path, cfg, cal))
    feat = compute_feature(ctx, h["feature_key"])
    base["cand_feature"] = sign * base["event_id"].map(feat)
    aug = standardize(base, cfg, extra={"cand_feature": feature_weight})
    plain = standardize(base, cfg)
    dev_end = cal.offset(holdout_start, -cfg.holding_days - EMBARGO_SESSIONS)
    dev_start = df["observable_date"].min()
    r_base = BacktestEngine(db_path, cfg, plain, cal).run(dev_start, dev_end, persist=False, name="dev_base")
    r_aug = BacktestEngine(db_path, cfg, aug, cal).run(dev_start, dev_end, persist=True, kind="hypothesis_dev",
                                                       name=f"{h['name']} (dev, augmented)")
    if progress_cb:
        progress_cb(0.75)
    r_aug2 = BacktestEngine(db_path, cfg.replace(cost_multiplier=2.0), aug, cal).run(dev_start, dev_end, persist=False)
    prior_sharpes = []
    led = load_ledger(db_path)
    for rj in led["results_json"].dropna():
        try:
            v = json.loads(rj).get("augmented_sharpe")
            if v is not None:
                prior_sharpes.append(float(v))
        except Exception:
            pass
    rets = r_aug.equity["equity"].pct_change().dropna()
    dsr = deflated_sharpe(rets, n_trials, prior_sharpes + [r_aug.metrics.get("sharpe", np.nan)])
    stages["deflated_sharpe"] = {**dsr, "passed": bool(np.isfinite(dsr.get("dsr", np.nan)) and dsr["dsr"] >= 0.95)}
    stages["cost_stress_2x"] = {"total_return_2x": r_aug2.metrics.get("total_return"),
                                "sharpe_2x": r_aug2.metrics.get("sharpe"),
                                "passed": bool((r_aug2.metrics.get("total_return") or -1) > 0)}
    stages["backtest"] = {"base_sharpe": r_base.metrics.get("sharpe"), "augmented_sharpe": r_aug.metrics.get("sharpe"),
                          "base_cagr": r_base.metrics.get("cagr"), "augmented_cagr": r_aug.metrics.get("cagr"),
                          "sharpe_improvement": (r_aug.metrics.get("sharpe") or 0) - (r_base.metrics.get("sharpe") or 0),
                          "dev_start": str(pd.Timestamp(dev_start).date()), "dev_end": str(pd.Timestamp(dev_end).date())}
    required = ["purged_cv", "incrementality", "correlation", "deflated_sharpe", "cost_stress_2x"]
    passed = all(stages[k]["passed"] for k in required)
    stages["holdout"]["unlockable"] = passed
    status = "passed_pre_holdout" if passed else "failed"
    mode, _ = data_caveats(db_path)
    results = {"augmented_sharpe": r_aug.metrics.get("sharpe"), "base_sharpe": r_base.metrics.get("sharpe"),
               "mean_ic": mean_ic, "mean_incremental_ic": mean_inc, "fm_t_adj": t_adj, "dsr": dsr.get("dsr")}
    eid = record_experiment(db_path, hypothesis_id, "validation", h["formula"],
                            {"feature_key": h["feature_key"], "feature_weight": feature_weight,
                             "expected_direction": h["expected_direction"], "strategy_config_hash": cfg.config_hash()},
                            results, stages, status, test_start=dev_start, test_end=dev_end,
                            backtest_run_id=r_aug.run_id, data_mode=mode)
    if not passed:
        failed = [k for k in required if not stages[k]["passed"]]
        transition(db_path, hypothesis_id, "failed", "system", "failed stages: " + ", ".join(failed))
    if progress_cb:
        progress_cb(1.0)
    return ValidationOutcome(eid, passed, stages, status)


def run_holdout(db_path: Path, hypothesis_id: str, cfg: StrategyConfig | None = None,
                feature_weight: float = 0.5) -> ValidationOutcome:
    """One-shot final 2-year holdout. Refuses unless pre-holdout stages passed and no holdout was run before."""
    cfg = cfg or StrategyConfig()
    led = load_ledger(db_path, hypothesis_id)
    if led.empty or not (led["status"] == "passed_pre_holdout").any():
        raise PermissionError("Holdout is locked: the hypothesis has not passed all pre-holdout stages.")
    if (led["kind"] == "holdout").any():
        raise PermissionError("Holdout already used for this hypothesis – it cannot be re-run (one-shot by design).")
    h = get_hypothesis(db_path, hypothesis_id)
    sign = 1.0 if (h["expected_direction"] or "positive").startswith("pos") else -1.0
    cal = load_calendar(db_path, cfg.ear_benchmark)
    base = compute_event_base(db_path, cfg, cal)
    ctx = FeatureContext(db_path, build_signals(db_path, cfg, cal))
    base["cand_feature"] = sign * base["event_id"].map(compute_feature(ctx, h["feature_key"]))
    aug = standardize(base, cfg, extra={"cand_feature": feature_weight})
    plain = standardize(base, cfg)
    hist = cal.sessions[: cal.n_historical]
    start = hist[-1] - pd.DateOffset(years=HOLDOUT_YEARS)
    r_b = BacktestEngine(db_path, cfg, plain, cal).run(start, hist[-1], persist=False)
    r_a = BacktestEngine(db_path, cfg, aug, cal).run(start, hist[-1], persist=True, kind="hypothesis_holdout",
                                                     name=f"{h['name']} (holdout)")
    passed = (r_a.metrics.get("sharpe") or -9) > (r_b.metrics.get("sharpe") or -9) and (r_a.metrics.get("total_return") or -1) > 0
    stages = {"holdout_start": str(start.date()), "base_sharpe": r_b.metrics.get("sharpe"),
              "augmented_sharpe": r_a.metrics.get("sharpe"), "augmented_return": r_a.metrics.get("total_return"),
              "passed": passed}
    eid = record_experiment(db_path, hypothesis_id, "holdout", h["formula"], {"feature_weight": feature_weight},
                            {"augmented_sharpe": r_a.metrics.get("sharpe")}, stages,
                            "passed_validation" if passed else "failed", test_start=start, test_end=hist[-1],
                            backtest_run_id=r_a.run_id)
    if passed:
        transition(db_path, hypothesis_id, "passed_validation", "system", "passed holdout")
    else:
        transition(db_path, hypothesis_id, "failed", "system", "failed holdout")
    return ValidationOutcome(eid, passed, stages, "passed_validation" if passed else "failed")


def signal_correlation_matrix(db_path: Path, cfg: StrategyConfig, feature_keys: list[str]) -> pd.DataFrame:
    cal = load_calendar(db_path, cfg.ear_benchmark)
    sig = build_signals(db_path, cfg, cal)
    q = sig[sig["qualifies"]].set_index("event_id")
    ctx = FeatureContext(db_path, sig)
    cols = {"SUE": q["sue"], "EAR": q["ear"], "Composite": q["composite"]}
    for k in feature_keys:
        try:
            cols[k] = compute_feature(ctx, k).reindex(q.index)
        except Exception:
            continue
    return pd.DataFrame(cols).corr(method="spearman")
