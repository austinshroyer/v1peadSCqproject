"""Candidate lifecycle and the human-approval gate.

    generated → evaluated → interesting / novelty_archived → under_validation
      → validation_failed | validation_passed → paper_trading → approved_for_live_consideration
    any state → retired

The engine sets the automatic states. ``paper_trading`` and
``approved_for_live_consideration`` require a NAMED human approver (not
'system', 'engine' or 'llm') and may only follow ``validation_passed`` /
``paper_trading`` respectively. Nothing in this module (or anywhere in S-ADE)
deploys a signal into a portfolio or places an order: these states are
research-registry records. Wiring an approved formula into the paper account
is a deliberate manual step outside the engine.
"""
from __future__ import annotations

STATUSES = ("generated", "evaluated", "interesting", "novelty_archived", "under_validation", "validation_failed",
            "validation_passed", "paper_trading", "approved_for_live_consideration", "retired")
HUMAN_ONLY = {"paper_trading", "approved_for_live_consideration"}
MACHINE_ACTORS = {"system", "engine", "llm", "ai", ""}

ALLOWED: dict[str, set[str]] = {
    "generated": {"evaluated", "retired"},
    "evaluated": {"interesting", "novelty_archived", "under_validation", "retired"},
    "interesting": {"novelty_archived", "under_validation", "retired"},
    "novelty_archived": {"interesting", "under_validation", "retired"},
    "under_validation": {"validation_failed", "validation_passed", "under_validation", "retired"},
    "validation_failed": {"under_validation", "retired"},
    "validation_passed": {"paper_trading", "retired"},
    "paper_trading": {"approved_for_live_consideration", "retired"},
    "approved_for_live_consideration": {"retired"},
    "retired": set(),
}


class LifecycleError(PermissionError):
    pass


def check_transition(current: str, new: str, actor: str) -> None:
    if new not in STATUSES:
        raise LifecycleError(f"unknown status '{new}'")
    if new not in ALLOWED.get(current, set()):
        raise LifecycleError(f"transition {current} → {new} is not allowed")
    if new in HUMAN_ONLY and (actor or "").strip().lower() in MACHINE_ACTORS:
        raise LifecycleError(f"'{new}' requires a named human approver")
