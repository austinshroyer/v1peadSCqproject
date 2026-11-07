from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from ai_research.experiment_ledger import load_ledger, record_experiment, verify_chain
from ai_research.features import FEATURES
from ai_research.generator import critique, generate_hypotheses, llm_available
from ai_research.hypotheses import (ALLOWED, REQUIRES_APPROVAL, STATUSES, Hypothesis, PromotionError, add_hypothesis,
                                    list_hypotheses, seed_registry, transition, update_hypothesis)
from ai_research.validation import run_holdout, signal_correlation_matrix, validate_hypothesis
from app.components import charts, state, ui

ui.header("AI Research Lab", "Skeptical hypothesis registry, validation pipeline and permanent experiment ledger")
db = state.db_path()
if seed_registry(db):
    st.toast("Seeded the registry with the research plan's feature families.")
cfg = state.strategy_cfg()
hyp = list_hypotheses(db)

st.caption("No hypothesis – manual or LLM-generated – can enter a portfolio automatically. Promotion to paper trading "
           "or live consideration requires a named human approver, and only after the full validation sequence "
           "including the one-shot two-year holdout.")
try:
    st.page_link("pages/stochastic_discovery_page.py", label="Stochastic Discovery – genetic-programming search for "
                 "relationships nobody hypothesised (shares this ledger and validation philosophy)", icon="🧬")
except Exception:  # page registry unavailable (e.g. page rendered standalone)
    st.caption("See also: Research → Stochastic Discovery.")
c = st.columns(len(STATUSES))
for i, s in enumerate(STATUSES):
    c[i].metric(s.replace("_", " "), int((hyp["status"] == s).sum()) if not hyp.empty else 0)

tabs = st.tabs(["Registry", "Review & test", "New hypothesis", "Experiment ledger", "Signal correlation", "Retired"])

with tabs[0]:
    fs = st.multiselect("Status", STATUSES, [s for s in STATUSES if s != "retired"])
    view = hyp[hyp["status"].isin(fs)] if fs else hyp
    st.dataframe(view[["hypothesis_id", "name", "family", "feature_key", "implementable", "expected_direction",
                       "status", "created_by", "created_at"]], hide_index=True, width="stretch", height=460)
    st.markdown("**Feature library** (what the system can actually compute)")
    st.dataframe(pd.DataFrame([{"feature_key": k, "description": v.description, "implementable": v.implementable,
                                "note": v.note} for k, v in FEATURES.items()]), hide_index=True, width="stretch")

with tabs[1]:
    if hyp.empty:
        st.caption("Registry empty.")
    else:
        labels = (hyp["name"] + " · " + hyp["status"] + " · " + hyp["hypothesis_id"]).tolist()
        pick = st.selectbox("Hypothesis", labels)
        h = hyp.iloc[labels.index(pick)].to_dict()
        hid = h["hypothesis_id"]
        c1, c2 = st.columns([1.3, 1])
        with c1:
            st.markdown(f"### {h['name']}")
            st.markdown(f"**Family:** {h['family']} · **Created by:** {h['created_by']} · **Status:** "
                        f"`{h['status']}` · **Expected direction:** {h['expected_direction']}")
            st.markdown(f"**Definition:** {h['feature_definition']}")
            st.markdown(f"**Formula:** `{h['formula']}`")
            st.markdown(f"**Data requirements:** {h['data_requirements']}")
            st.markdown(f"**Economic rationale:** {h['economic_rationale']}")
            st.markdown(f"**Holding period:** {h['holding_period']}")
            st.markdown(f"**Validation:** {h['validation_methodology']}")
            if h.get("notes"):
                st.caption(h["notes"])
            if h["implementable"]:
                st.success(f"Implementable via feature `{h['feature_key']}` – {h['implementation_note']}")
            else:
                st.error(f"Not testable with available data: {h['implementation_note']}")
        with c2:
            with st.form(f"edit_{hid}"):
                st.markdown("**Edit**")
                name = st.text_input("Name", h["name"])
                fk_opts = ["(none)"] + list(FEATURES)
                fk = st.selectbox("Feature key", fk_opts, index=fk_opts.index(h["feature_key"]) if h["feature_key"] in FEATURES else 0)
                formula = st.text_area("Formula", h["formula"], height=70)
                rat = st.text_area("Economic rationale", h["economic_rationale"], height=90)
                dirn = st.selectbox("Expected direction", ["positive", "negative"],
                                    index=0 if (h["expected_direction"] or "positive").startswith("pos") else 1)
                if st.form_submit_button("Save edits"):
                    update_hypothesis(db, hid, name=name, feature_key=None if fk == "(none)" else fk, formula=formula,
                                      economic_rationale=rat, expected_direction=dirn)
                    record_experiment(db, hid, "note", formula, {"edit": True}, notes="hypothesis edited")
                    st.rerun()

        st.markdown("---")
        a1, a2, a3 = st.columns(3)
        with a1:
            st.markdown("**Run validation (stages 1–7)**")
            w = st.slider("Feature weight in augmented composite", 0.1, 1.0, 0.5, 0.1, key=f"w_{hid}")
            if st.button("Validate", type="primary", disabled=not h["implementable"] or h["status"] in
                         ("retired", "paper_trading", "approved_for_live")):
                bar = st.progress(0.0, "Validating… (several backtests)")
                try:
                    out = validate_hypothesis(db, hid, cfg, w, progress_cb=lambda f: bar.progress(min(f, 1.0)))
                    st.session_state[f"val_{hid}"] = out.stages
                    st.rerun()
                except Exception as e:
                    st.error(f"Validation error: {e}")
        with a2:
            st.markdown("**Final 2-year holdout (one-shot)**")
            led = load_ledger(db, hid)
            unlock = (not led.empty) and (led["status"] == "passed_pre_holdout").any() and not (led["kind"] == "holdout").any()
            st.caption("Unlocked only after stages 1–7 pass; can be run once.")
            if st.button("Run holdout", disabled=not unlock):
                try:
                    out = run_holdout(db, hid, cfg)
                    st.success(f"Holdout {'PASSED' if out.passed else 'FAILED'}: {out.stages}")
                except PermissionError as e:
                    st.error(str(e))
        with a3:
            st.markdown("**Lifecycle**")
            nxt = sorted(ALLOWED.get(h["status"], set()))
            ns = st.selectbox("Move to", nxt) if nxt else None
            approver = st.text_input("Approver (your name – required for paper/live)", key=f"ap_{hid}")
            reason = st.text_input("Reason", key=f"rs_{hid}")
            if ns and st.button("Apply transition"):
                try:
                    transition(db, hid, ns, "user", reason, approver if ns in REQUIRES_APPROVAL else None)
                    if ns == "retired":
                        record_experiment(db, hid, "retirement", h["formula"], {}, status="retired",
                                          retirement_reason=reason or "retired by user")
                    st.rerun()
                except PromotionError as e:
                    st.error(str(e))

        led = load_ledger(db, hid)
        val = led[led["kind"].isin(["validation", "holdout"])]
        if not val.empty:
            last = val.iloc[-1]
            stages = json.loads(last["validation_json"])
            st.markdown(f"#### Latest validation · `{last['experiment_id']}` · status **{last['status']}** · "
                        f"trial #{last['trial_number']}")
            rows = []
            for k in ("purged_cv", "incrementality", "correlation", "deflated_sharpe", "cost_stress_2x"):
                if k in stages:
                    s = stages[k]
                    rows.append({"stage": k, "passed": s.get("passed"),
                                 "detail": json.dumps({kk: vv for kk, vv in s.items() if kk not in ("folds", "passed")},
                                                      default=str)[:220]})
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            if "purged_cv" in stages:
                fd = pd.DataFrame(stages["purged_cv"]["folds"])
                st.plotly_chart(charts.grouped_bars(fd, "fold", ["ic", "incremental_ic"], "Purged walk-forward CV – rank IC by fold",
                                                    240, ".3f"), width="stretch")
            if "holdout" in stages:
                st.caption(f"Holdout: {stages['holdout']}")
            if "approximations" in stages:
                st.caption("Approximations: " + "; ".join(stages["approximations"]))
            if llm_available() and st.button("Ask the LLM for a skeptical critique"):
                with st.spinner("Requesting critique…"):
                    try:
                        txt = critique(h, stages)
                        record_experiment(db, hid, "note", h["formula"], {"llm_critique": True}, notes=txt[:4000])
                        st.markdown(txt)
                    except Exception as e:
                        st.error(str(e))

with tabs[2]:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Manual hypothesis**")
        with st.form("new_hyp"):
            name = st.text_input("Hypothesis name")
            fam = st.selectbox("Family", ["Surprise quality", "Conditioning", "Earnings-release text", "Persistence",
                                          "Market reaction", "Other"])
            fk = st.selectbox("Feature key (must be implemented to test)", ["(none)"] + list(FEATURES))
            defi = st.text_area("Feature definition", height=60)
            formula = st.text_area("Exact formula", height=60)
            dreq = st.text_input("Data requirements")
            rat = st.text_area("Economic rationale", height=80)
            dirn = st.selectbox("Expected direction", ["positive", "negative"])
            hold = st.text_input("Expected holding period", "60 trading days")
            meth = st.text_input("Proposed validation", Hypothesis.__dataclass_fields__["validation_methodology"].default)
            if st.form_submit_button("Add to registry", type="primary"):
                if not name or not formula:
                    st.error("Name and formula are required.")
                else:
                    add_hypothesis(db, Hypothesis(name, fam, defi, formula, dreq, rat, dirn, hold, meth,
                                                  None if fk == "(none)" else fk, "manual"))
                    st.success("Added.")
                    st.rerun()
    with c2:
        st.markdown("**LLM-assisted generation**")
        if not llm_available():
            st.info("Set `ANTHROPIC_API_KEY` in Settings & Data to enable LLM-assisted generation. Manual entry works "
                    "without it.")
        else:
            n = st.number_input("How many", 1, 6, 3)
            focus = st.text_input("Focus (optional)", "")
            if st.button("Generate proposals"):
                with st.spinner("Asking the research assistant…"):
                    try:
                        props = generate_hypotheses(int(n), focus, hyp["name"].tolist())
                        st.session_state["llm_props"] = props
                    except Exception as e:
                        st.error(str(e))
            for i, p in enumerate(st.session_state.get("llm_props", [])):
                with st.container(border=True):
                    st.markdown(f"**{p.name}** · {p.family} · feature `{p.feature_key or 'needs implementation'}`")
                    st.markdown(f"`{p.formula}`")
                    st.caption(p.economic_rationale)
                    st.caption(p.notes or "")
                    if st.button("Add as proposed", key=f"addllm{i}"):
                        add_hypothesis(db, p)
                        st.session_state["llm_props"].pop(i)
                        st.rerun()
            st.caption("LLM proposals enter as `proposed` with created_by = llm and go through the same deterministic tests.")

with tabs[3]:
    led = load_ledger(db)
    ok, bad = verify_chain(db)
    st.markdown(("✅ Ledger hash chain intact" if ok else f"❌ Ledger chain broken at row {bad}") +
                f" · {len(led)} rows · append-only (rows are never updated or deleted)")
    if not led.empty:
        kinds = st.multiselect("Kinds", sorted(led["kind"].unique()))
        lv = led[led["kind"].isin(kinds)] if kinds else led
        st.dataframe(lv.sort_values("created_at", ascending=False)[["experiment_id", "created_at", "kind", "hypothesis_id",
                     "trial_number", "status", "feature_formula", "test_start", "test_end", "results_json",
                     "retirement_reason", "data_mode"]], hide_index=True, width="stretch", height=480)
        st.download_button("Export ledger CSV", led.to_csv(index=False), "experiment_ledger.csv", "text/csv")

with tabs[4]:
    keys = [k for k, v in FEATURES.items() if v.implementable]
    sel = st.multiselect("Candidate features", keys, ["revenue_surprise", "accruals", "sue_momentum", "volume_spike",
                                                      "reaction_intraday_drift"])
    if st.button("Compute correlation matrix"):
        with st.spinner("Computing features…"):
            st.session_state["corr"] = signal_correlation_matrix(db, cfg, sel)
    if "corr" in st.session_state:
        st.plotly_chart(charts.heatmap(st.session_state["corr"], "Spearman correlation – qualifying events", 460),
                        width="stretch")
        st.caption("Promotion requires |ρ| < 0.7 with SUE, EAR and the composite.")

with tabs[5]:
    ret = hyp[hyp["status"] == "retired"]
    if ret.empty:
        st.caption("No retired hypotheses.")
    else:
        st.dataframe(ret[["name", "family", "retirement_reason", "updated_at"]], hide_index=True, width="stretch")
    hist = state.q_live("SELECT * FROM signal_status_history ORDER BY changed_at DESC LIMIT 200")
    st.markdown("**Status history**")
    st.dataframe(hist, hide_index=True, width="stretch")
