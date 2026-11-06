"""Hypothesis registry (signal_registry) and the signal lifecycle.

Lifecycle:  proposed → in_development → testing → {failed | passed_validation}
            passed_validation → paper_trading → approved_for_live
            any → retired

Transitions INTO ``paper_trading`` and ``approved_for_live`` require an
explicit human approver name; no code path promotes automatically, and an
LLM-generated hypothesis can never approve itself. Every transition is written
to ``signal_status_history``.
"""
from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ai_research.features import FEATURES
from core.database import connect

STATUSES = ["proposed", "in_development", "testing", "failed", "passed_validation", "paper_trading",
            "approved_for_live", "retired"]
ALLOWED = {
    "proposed": {"in_development", "testing", "retired"},
    "in_development": {"testing", "proposed", "retired"},
    "testing": {"failed", "passed_validation", "in_development", "retired"},
    "failed": {"in_development", "testing", "retired"},
    "passed_validation": {"paper_trading", "retired", "in_development"},
    "paper_trading": {"approved_for_live", "retired", "passed_validation"},
    "approved_for_live": {"retired", "paper_trading"},
    "retired": {"proposed"},
}
REQUIRES_APPROVAL = {"paper_trading", "approved_for_live"}


@dataclass
class Hypothesis:
    name: str
    family: str
    feature_definition: str
    formula: str
    data_requirements: str
    economic_rationale: str
    expected_direction: str  # positive | negative
    holding_period: str = "60 trading days"
    validation_methodology: str = ("Purged walk-forward CV (5 folds, 5-session embargo) → trial-counted Deflated "
                                   "Sharpe → 2× cost stress → incremental Fama-MacBeth t-stat vs PEAD composite → "
                                   "correlation < 0.7 → final 2-year holdout")
    feature_key: str | None = None
    created_by: str = "manual"
    notes: str | None = None
    hypothesis_id: str = field(default_factory=lambda: f"hyp_{uuid.uuid4().hex[:10]}")


SEED: list[Hypothesis] = [
    Hypothesis("Revenue surprise (SURGE)", "Surprise quality", "Seasonal-random-walk standardized revenue surprise",
               "(Rev_q − (Rev_{q−4} + mean ΔRev_8)) / σ(ΔRev_8)", "XBRL quarterly revenue (SEC companyfacts)",
               "Revenue surprises are harder to manage than EPS and signal persistent demand shocks; "
               "Jegadeesh & Livnat (2006) find drift beyond SUE.", "positive", feature_key="revenue_surprise"),
    Hypothesis("Gross-margin change", "Surprise quality", "Year-over-year change in gross margin",
               "GP_q/Rev_q − GP_{q−4}/Rev_{q−4}", "XBRL GrossProfit (or Revenue − CostOfRevenue), Revenue",
               "Margin expansion indicates pricing power / operating leverage that analysts under-extrapolate.",
               "positive", feature_key="gross_margin_change"),
    Hypothesis("Accruals (earnings quality)", "Surprise quality", "Quarterly accruals scaled by assets",
               "(NetIncome_q − OCF_q) / TotalAssets_q", "XBRL NetIncomeLoss, OCF (YTD-differenced), Assets",
               "Sloan (1996): accrual-driven earnings are less persistent; high accruals should weaken drift.",
               "negative", feature_key="accruals"),
    Hypothesis("Earnings vs operating cash flow", "Surprise quality", "Sign agreement of earnings and OCF",
               "sign(NI_q) == sign(OCF_q) ? 1 : 0 (OCF/|NI| capped)", "XBRL NetIncomeLoss, OCF",
               "Cash-backed earnings surprises are more credible.", "positive", feature_key="ocf_to_earnings"),
    Hypothesis("SUE × institutional ownership", "Conditioning", "Interaction of SUE with institutional ownership",
               "SUE × IO%", "13F institutional holdings (not collected)",
               "Drift concentrates in low-IO stocks (slow information diffusion).", "negative",
               feature_key="sue_x_institutional"),
    Hypothesis("SUE × size", "Conditioning", "Interaction of SUE with log market cap",
               "SUE × ln(MarketCap / $1B)", "SUE, point-in-time market cap",
               "Drift is stronger in smaller firms with less attention.", "negative", feature_key="sue_x_size"),
    Hypothesis("SUE × prior volatility", "Conditioning", "Interaction of SUE with 60-day volatility",
               "SUE × σ_60d", "SUE, daily returns", "Higher uncertainty → slower incorporation of news.",
               "positive", feature_key="sue_x_prior_vol"),
    Hypothesis("Press-release tone", "Earnings-release text", "Net positive tone of Exhibit 99.1",
               "(pos − neg)/(pos + neg + 1) using a small finance lexicon", "8-K Exhibit 99.1 text (optional download)",
               "Soft information in releases is under-reacted to.", "positive", feature_key="press_release_tone"),
    Hypothesis("Guidance raised/lowered", "Earnings-release text", "Guidance language score",
               "+1 raised / −1 lowered / 0 none (regex)", "8-K Exhibit 99.1 text (optional download)",
               "Guidance revisions are value-relevant and slowly incorporated.", "positive",
               feature_key="guidance_score"),
    Hypothesis("Management uncertainty language", "Earnings-release text", "Uncertainty/hedging word share",
               "uncertainty words / total words", "8-K Exhibit 99.1 text (optional download)",
               "Hedged language signals weaker future performance.", "negative", feature_key="uncertainty_language"),
    Hypothesis("Consecutive positive SUE", "Persistence", "Streak of consecutive positive SUE readings",
               "count of consecutive quarters with SUE > 0 (incl. current)", "SUE history",
               "Earnings momentum: repeated surprises indicate under-reaction to persistent trends.",
               "positive", feature_key="consecutive_positive_sue"),
    Hypothesis("Earnings-surprise momentum", "Persistence", "Change in SUE vs previous quarter",
               "SUE_q − SUE_{q−1}", "SUE history", "Accelerating surprises extend drift.", "positive",
               feature_key="sue_momentum"),
    Hypothesis("Announcement volume spike", "Market reaction", "Abnormal dollar volume around announcement",
               "mean(DV_{day0}, DV_{day0+1}) / ADV20_{day0−2}", "Daily volume",
               "High-volume announcements attract attention (Gervais et al.); effect sign ambiguous.",
               "positive", feature_key="volume_spike"),
    Hypothesis("Opening gap vs intraday drift", "Market reaction", "Intraday continuation on reaction day",
               "Close_R / Open_R − 1 on the first reaction session", "Daily OHLC",
               "Continuation after the open indicates informed buying; reversal indicates over-reaction.",
               "positive", feature_key="reaction_intraday_drift"),
    Hypothesis("Analyst EPS surprise (consensus, FMP)", "Surprise quality", "EPS surprise vs analyst consensus",
               "(EPS_actual − EPS_consensus) / Price", "FMP earnings endpoint (CapEdge's vendor); FMP_API_KEY",
               "Consensus-based surprise captures expectations better than a time-series model; literature finds "
               "drift for both, with partial overlap (Livnat & Mendenhall 2006).", "positive",
               feature_key="analyst_eps_surprise"),
    Hypothesis("Analyst revenue surprise (FMP)", "Surprise quality", "Revenue surprise vs consensus",
               "(Rev_actual − Rev_consensus) / |Rev_consensus|", "FMP earnings endpoint; FMP_API_KEY",
               "Top-line beats are harder to engineer and may signal persistent demand.", "positive",
               feature_key="analyst_revenue_surprise"),
    Hypothesis("Street vs GAAP EPS gap", "Surprise quality", "Adjusted (vendor) EPS minus GAAP EPS",
               "(EPS_street − EPS_GAAP) / Price", "FMP earnings + SEC XBRL EPS",
               "Large adjustments may flag lower-quality earnings and weaker drift.", "negative",
               feature_key="street_vs_gaap_gap"),
    Hypothesis("Short-interest change", "Market reaction", "Change in short interest around earnings",
               "ΔSI / shares outstanding", "Historical short interest (not available free)",
               "Short sellers trade on information; rising SI predicts weaker drift.", "negative",
               feature_key="short_interest_change"),
]


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def add_hypothesis(db_path: Path, h: Hypothesis) -> str:
    spec = FEATURES.get(h.feature_key) if h.feature_key else None
    implementable = bool(spec and spec.implementable)
    note = spec.note if spec else ("No implemented feature function matches this hypothesis yet; it must be "
                                   "implemented in ai_research/features.py before testing.")
    with connect(db_path) as con:
        d = asdict(h)
        con.execute("""INSERT INTO signal_registry (hypothesis_id, name, family, feature_key, feature_definition, formula,
                       data_requirements, economic_rationale, expected_direction, holding_period, validation_methodology,
                       implementable, implementation_note, status, created_by, created_at, updated_at, notes)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'proposed', ?, ?, ?, ?)""",
                    [d["hypothesis_id"], d["name"], d["family"], d["feature_key"], d["feature_definition"], d["formula"],
                     d["data_requirements"], d["economic_rationale"], d["expected_direction"], d["holding_period"],
                     d["validation_methodology"], implementable, note, d["created_by"], _now(), _now(), d["notes"]])
        con.execute("INSERT INTO signal_status_history VALUES (?, ?, NULL, 'proposed', ?, 'created')",
                    [h.hypothesis_id, _now(), h.created_by])
    return h.hypothesis_id


def seed_registry(db_path: Path) -> int:
    with connect(db_path, read_only=True) as con:
        existing = set(r[0] for r in con.execute("SELECT name FROM signal_registry").fetchall())
    n = 0
    for h in SEED:
        if h.name not in existing:
            h2 = Hypothesis(**{**asdict(h), "hypothesis_id": f"hyp_{uuid.uuid4().hex[:10]}", "created_by": "seed"})
            add_hypothesis(db_path, h2)
            n += 1
    return n


def list_hypotheses(db_path: Path) -> pd.DataFrame:
    with connect(db_path, read_only=True) as con:
        return con.execute("SELECT * FROM signal_registry ORDER BY created_at").df()


def get_hypothesis(db_path: Path, hid: str) -> dict | None:
    with connect(db_path, read_only=True) as con:
        df = con.execute("SELECT * FROM signal_registry WHERE hypothesis_id = ?", [hid]).df()
    return None if df.empty else df.iloc[0].to_dict()


def update_hypothesis(db_path: Path, hid: str, **fields) -> None:
    allowed = {"name", "family", "feature_key", "feature_definition", "formula", "data_requirements",
               "economic_rationale", "expected_direction", "holding_period", "validation_methodology", "notes"}
    fields = {k: v for k, v in fields.items() if k in allowed}
    if not fields:
        return
    if "feature_key" in fields:
        spec = FEATURES.get(fields["feature_key"])
        fields["implementable"] = bool(spec and spec.implementable)
        fields["implementation_note"] = spec.note if spec else "No matching implemented feature"
    sets = ", ".join(f"{k} = ?" for k in fields)
    with connect(db_path) as con:
        con.execute(f"UPDATE signal_registry SET {sets}, updated_at = ? WHERE hypothesis_id = ?",
                    list(fields.values()) + [_now(), hid])


class PromotionError(RuntimeError):
    pass


def transition(db_path: Path, hid: str, new_status: str, changed_by: str, reason: str = "",
               approver: str | None = None) -> None:
    h = get_hypothesis(db_path, hid)
    if h is None:
        raise PromotionError("unknown hypothesis")
    old = h["status"]
    if new_status not in STATUSES:
        raise PromotionError(f"invalid status {new_status}")
    if new_status not in ALLOWED.get(old, set()):
        raise PromotionError(f"transition {old} → {new_status} not allowed")
    if new_status in REQUIRES_APPROVAL:
        if not approver or not approver.strip() or approver.strip().lower() in ("llm", "ai", "system", "auto"):
            raise PromotionError("promotion requires explicit approval by a named human user")
        if new_status == "paper_trading" and old != "passed_validation":
            raise PromotionError("only hypotheses that passed validation can enter paper trading")
    with connect(db_path) as con:
        extra = ""
        params: list = [new_status, _now()]
        if new_status in REQUIRES_APPROVAL:
            extra = ", approved_by = ?, approved_at = ?"
            params += [approver, _now()]
        if new_status == "retired":
            extra += ", retirement_reason = ?"
            params.append(reason or "retired by user")
        con.execute(f"UPDATE signal_registry SET status = ?, updated_at = ?{extra} WHERE hypothesis_id = ?",
                    params + [hid])
        con.execute("INSERT INTO signal_status_history VALUES (?, ?, ?, ?, ?, ?)",
                    [hid, _now(), old, new_status, approver or changed_by, reason])
