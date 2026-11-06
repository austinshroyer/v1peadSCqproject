"""Optional LLM-assisted hypothesis generation and critique (Claude API).

The LLM is a *skeptical research assistant*:

* It may only PROPOSE hypotheses. Proposals land in the registry with status
  ``proposed`` and ``created_by = 'llm'``; they are tested by the same
  deterministic validation pipeline as manual ideas and can never promote
  themselves (promotion requires a named human approver).
* Each proposal must map to an implemented ``feature_key`` or be marked as
  needing implementation; the model is told exactly which data exist so it
  does not invent unavailable inputs (analyst estimates, IO, short interest).
* ``critique`` asks the model to attack a validation result (multiple testing,
  look-ahead, data-mining risk).

Requires ``ANTHROPIC_API_KEY``. Without it, the UI hides the LLM buttons and
manual entry still works.
"""
from __future__ import annotations

import json
import os
from typing import Any

from ai_research.features import FEATURES
from ai_research.hypotheses import Hypothesis
from core.logging_utils import get_logger

log = get_logger(__name__)

SYSTEM = """You are a skeptical quantitative research assistant helping research post-earnings-announcement drift
(PEAD) in US small-cap equities. You propose candidate signals that might ADD INCREMENTAL information to an existing
composite of SUE (seasonal-random-walk standardized unexpected earnings) and EAR (3-day benchmark-adjusted
announcement return). You never claim a signal works; you state testable hypotheses with exact formulas and you
flag data-mining and look-ahead risks. Only use data the system actually has.

Data available (point-in-time): SEC XBRL quarterly EPS, revenue, net income, gross profit / cost of revenue,
operating cash flow, total assets, shares outstanding (all with filing timestamps); 8-K Item 2.02 timestamps;
daily OHLCV and returns (Yahoo, survivor-biased); IWM benchmark; optional press-release text (Exhibit 99.1);
OPTIONAL Financial Modeling Prep data (CapEdge's vendor) when configured: consensus EPS/revenue estimates and vendor
actuals per announcement, forward earnings-calendar snapshots, sector/industry, historical market cap.
NOT available: institutional ownership, short interest, options data, intraday data. Historical consensus estimates
are vendor-reconstructed and cannot be verified point-in-time.

Implemented feature keys you may reference: {keys}.
If your idea needs something else, set feature_key to null and explain in data_requirements."""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "hypotheses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "family": {"type": "string"},
                    "feature_key": {"type": ["string", "null"]},
                    "feature_definition": {"type": "string"},
                    "formula": {"type": "string"},
                    "data_requirements": {"type": "string"},
                    "economic_rationale": {"type": "string"},
                    "expected_direction": {"type": "string", "enum": ["positive", "negative"]},
                    "holding_period": {"type": "string"},
                    "validation_methodology": {"type": "string"},
                    "risks": {"type": "string"},
                },
                "required": ["name", "family", "feature_key", "feature_definition", "formula", "data_requirements",
                             "economic_rationale", "expected_direction", "holding_period", "validation_methodology",
                             "risks"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["hypotheses"],
    "additionalProperties": False,
}


def llm_available() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def _client():
    import anthropic

    return anthropic.Anthropic()


def _model() -> str:
    return os.getenv("PEAD_LLM_MODEL", "claude-opus-5-5")


def _call(system: str, user: str, schema: dict | None = None, max_tokens: int = 16000) -> str:
    """One Messages API call with refusal handling and server-side fallback (Claude API)."""
    import anthropic

    client = _client()
    kwargs: dict[str, Any] = dict(model=_model(), max_tokens=max_tokens, system=system,
                                  messages=[{"role": "user", "content": user}],
                                  output_config={"effort": "medium"})
    if schema is not None:
        kwargs["output_config"]["format"] = {"type": "json_schema", "schema": schema}
    try:
        resp = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
    except (TypeError, anthropic.BadRequestError) as e:  # older SDK / model without fallback support
        log.info("fallback-enabled call unavailable (%s); using standard call", e)
        resp = client.messages.create(**kwargs)
    if resp.stop_reason == "refusal":
        raise RuntimeError("The model declined this request.")
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
    if resp.stop_reason == "max_tokens":
        raise RuntimeError("LLM response truncated (max_tokens)")
    return text


def generate_hypotheses(n: int = 3, focus: str = "", existing_names: list[str] | None = None) -> list[Hypothesis]:
    import anthropic

    keys = ", ".join(k for k, v in FEATURES.items() if v.implementable)
    user = (f"Propose {n} distinct, testable PEAD-conditioning or surprise-quality hypotheses. "
            f"{'Focus: ' + focus + '. ' if focus else ''}"
            f"Avoid duplicating these existing hypotheses: {', '.join(existing_names or []) or 'none'}. "
            "Prefer ideas likely to be incremental to SUE and EAR (low correlation). Be explicit about the formula.")
    try:
        text = _call(SYSTEM.format(keys=keys), user, SCHEMA)
    except anthropic.AuthenticationError as e:
        raise RuntimeError("Invalid ANTHROPIC_API_KEY") from e
    except anthropic.RateLimitError as e:
        raise RuntimeError("Anthropic rate limit – try again shortly") from e
    except anthropic.APIConnectionError as e:
        raise RuntimeError("Could not reach the Anthropic API") from e
    data = json.loads(text)
    out = []
    for h in data.get("hypotheses", [])[:n]:
        fk = h.get("feature_key")
        if fk not in FEATURES:
            fk = None
        out.append(Hypothesis(
            name=h["name"][:120], family=h["family"][:60], feature_definition=h["feature_definition"],
            formula=h["formula"], data_requirements=h["data_requirements"], economic_rationale=h["economic_rationale"],
            expected_direction=h["expected_direction"], holding_period=h["holding_period"],
            validation_methodology=h["validation_methodology"], feature_key=fk, created_by="llm",
            notes=f"LLM-stated risks: {h.get('risks', '')}"))
    return out


def critique(hypothesis: dict, validation: dict) -> str:
    system = ("You are a skeptical reviewer of quantitative research. Identify every reason the result below might be "
              "spurious: multiple testing, look-ahead, survivorship, small samples, overlapping labels, regime "
              "dependence, implementation costs. Be concise and concrete; end with a recommendation "
              "(retire / refine / continue testing). Never recommend live deployment.")
    user = ("Hypothesis:\n" + json.dumps({k: hypothesis.get(k) for k in ("name", "formula", "economic_rationale",
                                                                          "expected_direction")}, default=str)
            + "\n\nValidation result:\n" + json.dumps(validation, default=str)[:20000])
    return _call(system, user, None, max_tokens=4000)
