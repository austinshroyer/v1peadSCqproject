"""Explanations of discoveries: a deterministic factual report + an optional LLM interpretation.

The deterministic report is built only from stored numbers. It never invents
an economic rationale – section 8 is empty unless an LLM interpretation was
requested, and anything the LLM writes is labelled SPECULATIVE.

The LLM (Claude, via the AI Research Lab's client) may interpret the formula,
suggest explanations, flag data-quality worries and propose variables. It
receives a read-only summary and its output is stored as a
``discovery_events`` row of kind ``llm_explanation``. It has no access to
validation results' write path and cannot change any status.
"""
from __future__ import annotations

import json
from pathlib import Path

from stochastic_discovery.novelty.archive import niche_label

SCHEMA = {
    "type": "object",
    "properties": {
        "interpretation": {"type": "string"},
        "possible_explanations": {"type": "array", "items": {"type": "string"}},
        "data_quality_concerns": {"type": "array", "items": {"type": "string"}},
        "conditional_logic_explained": {"type": "string"},
        "suggested_variables": {"type": "array", "items": {"type": "string"}},
        "skeptical_assessment": {"type": "string"},
    },
    "required": ["interpretation", "possible_explanations", "data_quality_concerns", "conditional_logic_explained",
                 "suggested_variables", "skeptical_assessment"],
    "additionalProperties": False,
}

SYSTEM = """You are a skeptical quantitative researcher reviewing a formula found by a genetic-programming search over
US small-cap earnings-event data (PEAD research). Thousands of formulas were screened, so any single result may be a
data-mining artefact. Interpret the formula in plain language, explain any conditional logic, list possible economic
explanations (clearly hypothetical), list concrete data-quality or look-ahead concerns, and suggest variables that
could help test the idea. Never claim the signal works, never recommend deployment, and say plainly when no economic
story is convincing. Variables are measured at the decision close (day 0+1); labels are forward IWM-excess returns."""


def factual_report(cand: dict, metrics: dict, validation: dict | None, variables: dict | None = None,
                   llm: dict | None = None) -> dict:
    var_desc = variables or {}
    vars_ = [v for v in (cand.get("variables") or "").split(",") if v]
    ic_y = metrics.get("ic_by_year") or {}
    pos_years = sorted(int(y) for y, v in ic_y.items() if v is not None and v * (metrics.get("direction") or 1) > 0)
    neg_years = sorted(int(y) for y, v in ic_y.items() if v is not None and v * (metrics.get("direction") or 1) <= 0)
    corr = metrics.get("corr_existing") or {}
    vstat = "not validated"
    if validation:
        failed = [k for k, s in validation.items() if isinstance(s, dict) and s.get("required", True)
                  and s.get("passed") is False]
        vstat = "passed all pre-holdout stages" if not failed else "FAILED: " + ", ".join(failed)
    d = metrics.get("direction", 1) or 1
    return {
        "1_expression": {"formula": cand.get("formula"), "canonical": f"{cand.get('sexpr')}@{cand.get('horizon')}",
                         "horizon_sessions": cand.get("horizon"), "nodes": cand.get("n_nodes"),
                         "depth": cand.get("depth")},
        "2_variables": {v: var_desc.get(v, "") for v in vars_},
        "3_relationship": (f"Higher values predict {'higher' if d > 0 else 'lower'} IWM-excess returns over the next "
                           f"{cand.get('horizon')} sessions (direction learned out-of-sample). OOS rank IC "
                           f"{_f(metrics.get('oos_ic'))} (t {_f(metrics.get('oos_ic_t'), 2)}); in-sample IC "
                           f"{_f(metrics.get('ic_insample'))}; net top-quintile return "
                           f"{_f(metrics.get('net_top_quintile'))}."),
        "4_periods": {"years_with_expected_sign": pos_years, "years_against": neg_years},
        "5_relationship_with_existing_signals": {k: _f(v) for k, v in corr.items()},
        "6_novelty": {"novelty_score": _f(cand.get("novelty")),
                      "niche": niche_label(tuple(int(x) for x in cand["niche"])) if cand.get("niche") else None},
        "7_statistical_limitations": [
            "Discovered by searching many formulas on the same discovery period – selection bias inflates every "
            "in-sample and inner-OOS statistic.",
            f"Validation status: {vstat}.",
            "Survivorship bias in price data (Yahoo serves current tickers only) for real-data runs.",
            "Monthly IC t-statistics use an overlap adjustment, not a full Newey–West correction.",
        ],
        "8_possible_economic_explanations": (llm or {}).get("possible_explanations", []),
        "9_evidence_status": ("SPECULATIVE (LLM interpretation; not empirically tested)" if llm else
                              "No economic explanation is assumed. The relationship is purely empirical."),
        "llm": llm,
    }


def _f(v, nd=4):
    try:
        return None if v is None else round(float(v), nd)
    except (TypeError, ValueError):
        return None


def llm_interpret(db: Path, candidate_id: str, actor: str = "user") -> dict:
    """Ask Claude for an interpretation and store it (read-only w.r.t. validation and lifecycle)."""
    from ai_research.generator import _call, llm_available
    from stochastic_discovery.registry import store
    if not llm_available():
        raise RuntimeError("ANTHROPIC_API_KEY is not set – LLM interpretation unavailable.")
    c = store.candidate(db, candidate_id)
    m = store.candidate_metrics(db, candidate_id)
    payload = {"formula": c["formula"], "canonical": c["sexpr"], "horizon_sessions": c["horizon"],
               "variables": c["variables"], "oos_ic": m.get("oos_ic"), "oos_ic_t": m.get("oos_ic_t"),
               "ic_by_year": m.get("ic_by_year"), "ic_by_size": m.get("ic_by_size"),
               "ic_by_regime": m.get("ic_by_regime"), "ic_by_horizon": m.get("ic_by_horizon"),
               "corr_existing": m.get("corr_existing"), "quintile_profile": m.get("quintile_profile"),
               "trials_screened": store.trial_counts(db)["total"]}
    text = _call(SYSTEM, "Candidate:\n" + json.dumps(payload, default=str), SCHEMA, max_tokens=4000)
    out = json.loads(text)
    out["label"] = "SPECULATIVE – generated by an LLM, not empirically supported"
    store.log_event(db, c["run_id"], candidate_id, "llm_explanation", f"llm (requested by {actor})", out)
    return out
