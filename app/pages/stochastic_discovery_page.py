"""Stochastic Discovery – the S-ADE research laboratory (part of the AI Research Lab)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components import charts, state, ui
from core.database import init_db
from stochastic_discovery.config import DiscoveryConfig, mode_preset
from stochastic_discovery.evaluation.candidate_evaluator import FP_NAMES, OBJECTIVES
from stochastic_discovery.expressions.expression_tree import Node
from stochastic_discovery.expressions.operators import REGISTRY, operator_table
from stochastic_discovery.expressions.parser import parse_expression
from stochastic_discovery.novelty.archive import NICHE_LABELS, niche_label
from stochastic_discovery.registry import store
from stochastic_discovery.registry.lifecycle import STATUSES, LifecycleError

ui.header("Stochastic Discovery", "Genetic-programming search for new predictive relationships · novelty search · "
          "MAP-Elites · NSGA-II · skeptical validation")
db = state.db_path()
init_db(db)
st.caption("A research laboratory, not a trading bot: the engine generates, evolves, evaluates and archives formulas, "
           "but it never deploys a signal or places an order. Promotion beyond validation requires a named human "
           "approver. A high fitness score is not evidence – only the validation centre (multiple-testing corrections, "
           "null-search calibration, one-shot holdout) speaks to credibility.")


# ------------------------------------------------------------------ cached helpers
@st.cache_resource(show_spinner="Building the point-in-time discovery dataset…", max_entries=2)
def _dataset(db_str: str, version: str, cfg_json: str):
    from config.settings import StrategyConfig
    from stochastic_discovery.integration.data_adapter import load_dataset
    return load_dataset(Path(db_str), StrategyConfig.from_dict(json.loads(cfg_json)))


def dataset():
    return _dataset(str(db), state.data_version(), state.strategy_cfg().to_json())


def qq(sql: str, params: list | None = None) -> pd.DataFrame:
    try:
        return store.q(db, sql, params or [])
    except Exception:
        return pd.DataFrame()


STATE_STYLE = {  # reserved status colours + icon + label (never colour alone)
    "validation_passed": ("good", "✓", "Statistically validated"),
    "paper_trading": ("good", "✓", "Paper trading (human-approved)"),
    "approved_for_live_consideration": ("good", "✓", "Approved for live consideration"),
    "interesting": ("warning", "▲", "Interesting – unvalidated"),
    "under_validation": ("warning", "◆", "Under validation"),
    "validation_failed": ("critical", "✕", "Failed validation"),
    "novelty_archived": ("info", "●", "Novel – unvalidated"),
    "evaluated": ("info", "○", "Evaluated"),
    "retired": ("muted", "■", "Retired / redundant"),
    "generated": ("muted", "·", "Generated"),
}


def state_badge(s: str) -> str:
    kind, icon, label = STATE_STYLE.get(s, ("muted", "?", s))
    col = {"info": charts.S(0), "muted": "#898781"}.get(kind, ui.STATUS_COLORS.get(kind, "#898781"))
    return (f'<span class="pead-badge"><span class="pead-dot" style="background:{col}"></span>{icon} {label}</span>')


def tree_dot(node: Node) -> str:
    lines = ['digraph G { rankdir=TB; bgcolor="transparent"; node [shape=box, style="rounded", fontname="Helvetica", '
             'fontsize=11, color="#898781", fontcolor="#898781"]; edge [color="#898781"];']
    counter = [0]

    def add(n: Node) -> str:
        counter[0] += 1
        nid = f"n{counter[0]}"
        if n.kind == "op":
            p = ",".join(f"{k}={v}" for k, v in n.params.items())
            label = n.name.upper() + (f"\\n{p}" if p else "")
            shape = "ellipse"
        elif n.kind == "var":
            label, shape = n.name, "box"
        else:
            label, shape = f"{n.value:.3g}", "plaintext"
        lines.append(f'{nid} [label="{label}", shape={shape}];')
        for c in n.children:
            lines.append(f"{nid} -> {add(c)};")
        return nid
    add(node)
    lines.append("}")
    return "\n".join(lines)


def fmt(v, d=3):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"


SORTS = {"OOS t (high → low)": ("predictive", False), "OOS t (low → high)": ("predictive", True),
         "Newest first": ("created_at", False), "Oldest first": ("created_at", True),
         "Novelty (high → low)": ("novelty", False), "Simplest first": ("complexity", True)}


def candidate_filters(key: str, frame: pd.DataFrame, search_variables: bool = False) -> tuple[pd.DataFrame, int]:
    """Run / search / sort / list-size controls shared by the explorer and the validation centre.
    Returns the filtered, sorted frame and how many rows to list (the rest stay reachable by filtering)."""
    c = st.columns([2.2, 2, 1.5, 1])
    counts = frame["run_id"].value_counts()
    rr = real_runs[real_runs["run_id"].isin(counts.index)] if not real_runs.empty else real_runs
    run_ids = ["__all__"] + rr["run_id"].tolist()
    started = dict(zip(rr["run_id"], rr["started_at"])) if not rr.empty else {}

    def run_label(r):
        if r == "__all__":
            return f"All runs ({len(frame):,})"
        ts = pd.Timestamp(started.get(r)).strftime("%Y-%m-%d %H:%M") if pd.notna(started.get(r)) else ""
        return f"{r} · {ts} · {int(counts.get(r, 0)):,}"
    run = c[0].selectbox("Run", run_ids, format_func=run_label, key=f"{key}_run")
    q = c[1].text_input("Search id / formula" + (" / variables" if search_variables else ""), key=f"{key}_q")
    sort = c[2].selectbox("Sort by", list(SORTS), key=f"{key}_sort")
    limit = int(c[3].number_input("List size", 50, 20000, 500, 50, key=f"{key}_lim"))
    v = frame if run == "__all__" else frame[frame["run_id"] == run]
    if q:
        hit = (v["candidate_id"].str.contains(q, case=False, regex=False)
               | v["formula"].fillna("").str.contains(q, case=False, regex=False))
        if search_variables:
            hit |= v["variables"].fillna("").str.contains(q, case=False, regex=False)
        v = v[hit]
    col, asc = SORTS[sort]
    v = v.sort_values(col, ascending=asc, na_position="last", kind="stable")
    return v, limit


# ------------------------------------------------------------------ data
runs = qq("SELECT * FROM discovery_runs ORDER BY started_at DESC")
real_runs = runs[~runs["is_null"].fillna(False)] if not runs.empty else runs
cands = qq("""SELECT candidate_id, run_id, generation, origin, formula, sexpr, horizon, variables, n_nodes, depth,
                     complexity, valid, invalid_reason, duplicate_of, predictive, novelty, stability, simplicity,
                     independence, oos_ic, oos_ic_t, ic_insample, incremental_oos_ic, net_top_quintile, coverage,
                     pareto_rank, niche, status, retirement_reason, created_at
              FROM candidate_signals WHERE NOT is_null""")
active = runs[runs["status"].isin(["running", "paused", "queued", "building dataset"])] if not runs.empty else runs

tabs = st.tabs(["Dashboard", "Configure & launch", "Live evolution", "Candidate explorer", "Novelty archive",
                "Validation centre", "Discovery history", "Registries"])

# =================================================================== A. dashboard
with tabs[0]:
    trials = store.trial_counts(db)
    arch = qq("SELECT DISTINCT candidate_id, archive_type FROM novelty_archive WHERE NOT is_null")
    gens = qq("SELECT COUNT(*) AS n FROM candidate_generations g JOIN discovery_runs r USING (run_id) WHERE NOT r.is_null")
    c = st.columns(6)
    c[0].metric("Discovery runs", len(real_runs))
    c[1].metric("Candidates generated", f"{trials['sade_generated']:,}")
    c[2].metric("Scored (trials)", f"{trials['sade_scored']:,}", help="Behaviourally unique candidates evaluated "
                "against labels – the search size used by every multiple-testing correction.")
    c[3].metric("Generations", int(gens["n"][0]) if not gens.empty else 0)
    c[4].metric("Evolving now", int(active["run_id"].nunique()) if not active.empty else 0)
    c[5].metric("Novelty archive", int(arch["candidate_id"].nunique()) if not arch.empty else 0)
    c = st.columns(6)
    stc = cands["status"].value_counts() if not cands.empty else pd.Series(dtype=int)
    c[0].metric("Interesting", int(stc.get("interesting", 0)))
    c[1].metric("Under validation", int(stc.get("under_validation", 0)))
    c[2].metric("Passed validation", int(stc.get("validation_passed", 0) + stc.get("paper_trading", 0)
                                         + stc.get("approved_for_live_consideration", 0)))
    c[3].metric("Failed validation", int(stc.get("validation_failed", 0)))
    best = cands[cands["valid"] & cands["duplicate_of"].isna()] if not cands.empty else cands
    c[4].metric("Best OOS IC t", fmt(best["predictive"].max(), 2) if not best.empty else "–",
                help="Walk-forward OOS rank-IC t-statistic on the discovery period. Selection-biased: thousands of "
                     "formulas were screened on the same months.")
    secs = float(runs["eval_seconds"].fillna(0).sum()) if not runs.empty else 0.0
    c[5].metric("Compute used", f"{secs / 60:.1f} min",
                help=f"{(trials['sade_generated'] / secs if secs else 0):.0f} candidates / evaluation-second")
    if cands.empty:
        ui.empty_state("No discoveries yet.", "Open **Configure & launch**, keep the defaults and press **Launch**.")
    else:
        l, r = st.columns(2)
        with l:
            st.markdown("**Most novel discoveries** (behaviourally furthest from everything else)")
            st.dataframe(best.nlargest(10, "novelty")[["formula", "horizon", "novelty", "predictive", "status"]],
                         hide_index=True, width="stretch")
        with r:
            st.markdown("**Strongest out-of-sample relationships** (unvalidated unless stated)")
            st.dataframe(best.nlargest(10, "predictive")[["formula", "horizon", "predictive", "oos_ic", "status"]],
                         hide_index=True, width="stretch")
        g = qq("""SELECT g.run_id, g.generation, g.diversity, g.best_predictive, g.mean_novelty FROM candidate_generations g
                  JOIN discovery_runs r USING (run_id) WHERE NOT r.is_null ORDER BY g.created_at""")
        if not g.empty:
            last = g[g["run_id"] == g["run_id"].iloc[-1]]
            fig = go.Figure(go.Scatter(x=last["generation"], y=last["diversity"], mode="lines+markers",
                                       line=dict(width=2, color=charts.S(0)), marker=dict(size=8),
                                       hovertemplate="gen %{x}: %{y:.2f}<extra>diversity</extra>"))
            st.plotly_chart(charts.base_layout(fig, f"Population diversity – latest run {last['run_id'].iloc[0]}",
                                               260, legend=False), width="stretch")

# =================================================================== B. configure
with tabs[1]:
    mode = st.radio("Operating mode", ["exploratory", "evolutionary", "validation"], index=1, horizontal=True,
                    help="Exploratory = broad random search, strong novelty pressure. Evolutionary = develop promising "
                         "populations (seeded from the archive). Validation = no generation; rigorous tests in the "
                         "Validation centre.")
    if mode == "validation":
        st.info("Validation mode does not generate candidates. Open the **Validation centre** tab, pick candidates and "
                "run the full test sequence there.")
    else:
        p = mode_preset(mode)
        try:
            ds = dataset()
        except Exception as e:
            ds = None
            st.error(f"Could not build the discovery dataset: {e}")
        if ds is not None:
            with st.form("sade_cfg"):
                c = st.columns(4)
                pop = c[0].number_input("Population size", 8, 2000, p.population_size, 10)
                gens_n = c[1].number_input("Generations", 1, 500, p.generations)
                mut = c[2].slider("Mutation rate", 0.0, 1.0, p.mutation_rate, 0.05)
                xo = c[3].slider("Crossover rate", 0.0, 1.0, p.crossover_rate, 0.05)
                c = st.columns(4)
                sel = c[0].selectbox("Selection", ["tournament", "novelty_tournament", "random"],
                                     ["tournament", "novelty_tournament", "random"].index(p.selection_method))
                init = c[1].selectbox("Initial population", ["ramped", "grow", "full"])
                mdepth = c[2].slider("Max depth", 2, 10, p.max_depth)
                mnodes = c[3].slider("Max nodes (complexity cap)", 5, 80, p.max_nodes)
                c = st.columns(4)
                nw = c[0].slider("Novelty weighting", 0.0, 1.0, p.novelty_weight, 0.05,
                                 help="Share of survivor slots filled purely by novelty.")
                imm = c[1].slider("Immigrant rate", 0.0, 0.6, p.immigrant_rate, 0.05)
                elite = c[2].number_input("Elites kept", 0, 50, p.elite_count)
                seed = c[3].number_input("Random seed", 0, 2 ** 31 - 1, 42)
                c = st.columns(4)
                hz = c[0].multiselect("Target horizons (sessions)", [5, 10, 20, 40, 60], [5, 10, 20, 40, 60])
                objs = c[1].multiselect("Objectives", list(OBJECTIVES), list(OBJECTIVES))
                workers = c[2].number_input("Worker processes", 1, 16, 1)
                budget = c[3].number_input("Budget (minutes, 0 = none)", 0.0, 1440.0, 0.0)
                vcat = pd.Series(ds.var_category)
                vars_ = st.multiselect("Variables", sorted(ds.var_types), sorted(ds.var_types),
                                       help="All variables that exist in this database with ≥ 20 % coverage.")
                ops = st.multiselect("Operators", sorted(REGISTRY), sorted(REGISTRY))
                seed_arch = st.checkbox("Seed from the archive of previous runs", p.seed_from_archive)
                st.markdown("**Validation-guided elitism** (optional; slow with backtests)")
                vsel = st.checkbox(
                    "Validate the top semi-elites each generation and carry the best validation scores forward",
                    value=False, key="vs_on",
                    help="Each active generation runs validation stages 1–8 (discovery data only, never the "
                         "holdout) on the top N candidates by OOS t. The ones passing the most stages become the "
                         "generation's elites instead of the best OOS t. Their later formal validation is then "
                         "biased upward – the holdout is the unbiased test for them.")
                c = st.columns(4)
                vs_n = c[0].number_input("Semi-elites validated (N)", 1, 200, 10, key="vs_n")
                vs_k = c[1].number_input("Validated elites kept", 1, 200, 3, key="vs_k")
                vs_every = c[2].number_input("Every N generations", 1, 100, 1, key="vs_every")
                vs_perm = c[3].number_input("Permutations per validation", 20, 1000, 100, 10, key="vs_perm")
                vs_bt = st.checkbox("Include backtest stages (adds ~25 s per validation)", value=False,
                                    key="vs_bt")
                c = st.columns(2)
                est = c[0].form_submit_button("Estimate cost")
                go_ = c[1].form_submit_button("Launch discovery run", type="primary")
            cfg = DiscoveryConfig(mode=mode, population_size=int(pop), generations=int(gens_n), mutation_rate=mut,
                                  crossover_rate=xo, selection_method=sel, init_method=init, max_depth=mdepth,
                                  max_nodes=mnodes, init_max_depth=min(p.init_max_depth, mdepth), novelty_weight=nw,
                                  immigrant_rate=imm, elite_count=int(elite), seed=int(seed),
                                  horizons=tuple(sorted(hz)) or (20,), objectives=tuple(objs) or ("predictive",),
                                  n_workers=int(workers), max_minutes=budget or None, variables=vars_ or None,
                                  operators=ops or None, seed_from_archive=seed_arch, validation_selection=vsel,
                                  vs_candidates=int(vs_n), vs_elites=int(vs_k), vs_every=int(vs_every),
                                  vs_permutations=int(vs_perm), vs_backtests=vs_bt)
            errs = cfg.validate()
            for e in errs:
                st.error(e)
            if (est or go_) and not errs:
                from stochastic_discovery.runner import estimate_cost
                e = estimate_cost(ds, cfg)
                st.session_state["sade_estimate"] = e
                st.info(f"≈ **{e['estimated_minutes']:.1f} min** for ~{e['expected_evaluations']:,} evaluations "
                        f"({e['seconds_per_candidate'] * 1000:.0f} ms each, {e['workers']} worker(s)); "
                        f"{e['n_variables']} variables × {e['n_operators']} operators."
                        + (f" Includes up to **{e['validation_minutes_max']:.1f} min** of in-loop validation "
                           f"({e['max_loop_validations']:,} validations at ~{e['validation_seconds_each']:.1f} s; "
                           f"semi-elites that survive are not re-validated, so usually less)."
                           if "max_loop_validations" in e else ""))
                if cfg.validation_selection:
                    st.warning("Validation-guided elitism selects on stages 1–8, so candidates from this run will "
                               "look better in formal validation than they are. Run your null searches with the "
                               "same setting, and treat the one-shot holdout as the real test.")
            if go_ and not errs:
                from stochastic_discovery.runner import launch_background
                rid = launch_background(db, cfg, state.data_mode() == "DEMO", ds.name,
                                        st.session_state.get("sade_estimate"))
                st.success(f"Run `{rid}` started in the background. Follow it in **Live evolution**.")
            st.caption(f"Dataset: {ds.meta.get('n_events', 0):,} events · {ds.meta.get('n_eligible', 0):,} eligible · "
                       f"{ds.meta.get('first_date')} → {ds.meta.get('last_date')} · holdout from "
                       f"**{ds.meta.get('holdout_start')}** (never used by discovery) · dataset hash "
                       f"`{ds.meta.get('dataset_hash')}`")

# =================================================================== C. live monitor
with tabs[2]:
    if runs.empty:
        ui.empty_state("No runs yet.")
    else:
        labels = (runs["run_id"] + " · " + runs["mode"].fillna("") + (" · NULL:" + runs["null_kind"].fillna(""))
                  .where(runs["is_null"].fillna(False), "") + " · " + runs["status"].fillna("")).tolist()
        pick = st.selectbox("Run", labels, key="live_run")
        rid = runs.iloc[labels.index(pick)]["run_id"]

        @st.fragment(run_every=4 if not active.empty else None)
        def monitor():
            r = store.get_run(db, rid) or {}
            cfg = json.loads(r.get("config_json") or "{}")
            c = st.columns(6)
            c[0].markdown("Status<br>" + ui.status_badge("RUNNING" if r.get("status") == "running" else
                                                       ("PAUSED" if r.get("status") == "paused" else "NORMAL"),
                                                       r.get("status")), unsafe_allow_html=True)
            c[1].metric("Generation", f"{r.get('generations_done') or 0} / {cfg.get('generations', '?')}")
            c[2].metric("Evaluated", f"{r.get('n_evaluated') or 0:,}")
            c[3].metric("New trials", f"{r.get('n_new_trials') or 0:,}")
            c[4].metric("Duplicates skipped", f"{r.get('n_duplicates') or 0:,}")
            c[5].metric("Eval time", f"{(r.get('eval_seconds') or 0):.0f}s")
            if r.get("status") in ("running", "paused", "queued", "building dataset"):
                b = st.columns(4)
                if b[0].button("Pause", disabled=r.get("status") == "paused"):
                    store.set_control(db, rid, "pause")
                    st.rerun()
                if b[1].button("Resume", disabled=r.get("status") != "paused"):
                    store.set_control(db, rid, "run")
                    st.rerun()
                if b[2].button("Terminate", type="secondary"):
                    store.set_control(db, rid, "terminate")
                    st.rerun()
                from stochastic_discovery.runner import stale_runs
                if rid in stale_runs(db):
                    b[3].warning("Process not alive")
                    if b[3].button("Mark as failed"):
                        store.update_run(db, rid, status="failed", message="process died", finished_at=store.now())
                        st.rerun()
            if r.get("message"):
                st.warning(r["message"])
            g = store.q(db, "SELECT * FROM candidate_generations WHERE run_id = ? ORDER BY generation", [rid])
            if g.empty:
                st.caption("Waiting for the first generation…")
                return
            if cfg.get("validation_selection"):
                vrows = []
                for gr in g.itertuples():
                    sj = json.loads(gr.stats_json or "{}")
                    if "validated" in sj:
                        forms = [(store.candidate(db, x) or {}).get("formula") or x for x in sj["validation_elites"]]
                        vrows.append({"generation": gr.generation, "semi-elites validated": sj["validated"],
                                      "best score (stages passed + tie-break)": sj["best_validation_score"],
                                      "validated elites kept": " · ".join(str(f)[:60] for f in forms)})
                st.markdown(f"**Validation-guided elitism** – top {cfg.get('vs_candidates')} by OOS t validated, "
                            f"best {cfg.get('vs_elites')} kept, every {cfg.get('vs_every')} generation(s)"
                            + (", with backtests" if cfg.get("vs_backtests") else ""))
                if vrows:
                    st.dataframe(pd.DataFrame(vrows), hide_index=True, width="stretch")
                else:
                    st.caption("No validation step has run yet.")
            l, rr = st.columns(2)
            with l:
                fig = go.Figure()
                for i, (col, name) in enumerate((("best_predictive", "best OOS t"), ("median_predictive",
                                                                                   "median OOS t"))):
                    fig.add_trace(go.Scatter(x=g["generation"], y=g[col], name=name, mode="lines+markers",
                                             line=dict(width=2, color=charts.S(i)), marker=dict(size=8)))
                st.plotly_chart(charts.base_layout(fig, "Fitness over generations", 280), width="stretch")
            with rr:
                fig = go.Figure()
                for i, (col, name) in enumerate((("diversity", "behavioural diversity"), ("mean_novelty",
                                                                                         "mean novelty"))):
                    fig.add_trace(go.Scatter(x=g["generation"], y=g[col], name=name, mode="lines+markers",
                                             line=dict(width=2, color=charts.S(i)), marker=dict(size=8)))
                st.plotly_chart(charts.base_layout(fig, "Diversity over generations", 280), width="stretch")
            pc = store.q(db, "SELECT predictive, novelty, complexity FROM candidate_signals WHERE run_id = ? AND valid "
                             "AND duplicate_of IS NULL", [rid])
            c3 = st.columns(3)
            for i, (col, t) in enumerate((("predictive", "Fitness (OOS IC t)"), ("novelty", "Novelty"),
                                          ("complexity", "Complexity"))):
                with c3[i]:
                    st.plotly_chart(charts.histogram(pc[col], t, 220), width="stretch")
            st.markdown("**Variation statistics**")
            st.dataframe(g[["generation", "n_offspring", "n_valid", "n_new_trials", "n_duplicates", "n_mutations",
                            "n_crossovers", "n_immigrants", "n_failed_variation", "archive_size", "elite_cells",
                            "n_interesting", "elapsed_seconds"]], hide_index=True, width="stretch")
            top = store.q(db, """SELECT candidate_id, formula, horizon, predictive, novelty, stability, independence,
                                        complexity, status FROM candidate_signals WHERE run_id = ? AND valid AND
                                        duplicate_of IS NULL ORDER BY predictive DESC LIMIT 15""", [rid])
            st.markdown("**Best candidates in this run**")
            st.dataframe(top, hide_index=True, width="stretch")
            if r.get("summary_json"):
                pars = json.loads(r["summary_json"]).get("parsimonious")
                if pars:
                    st.caption(f"Parsimony pick (simplest within 0.5 t of the best): `{pars['formula']}` "
                               f"(t {pars['predictive']:.2f}, complexity {pars['complexity']:.1f})")
        monitor()

# =================================================================== D. explorer
with tabs[3]:
    if cands.empty:
        ui.empty_state("No candidates yet.")
    else:
        v, limit = candidate_filters("exp", cands, search_variables=True)
        c = st.columns([3, 1, 1])
        sts = c[0].multiselect("Status", list(STATUSES), [s for s in STATUSES if s not in ("retired", "generated")])
        minp = c[1].number_input("Min OOS t", -10.0, 10.0, -10.0, 0.5)
        only_valid = c[2].checkbox("Valid only", True)
        if sts:
            v = v[v["status"].isin(sts)]
        if only_valid:
            v = v[v["valid"] & v["duplicate_of"].isna()]
        v = v[v["predictive"].fillna(-10) >= minp]
        st.caption(f"{len(v):,} candidates match" + (f" · listing the first {limit:,} (change the run, search, "
                                                     f"sort or list size to reach the rest)" if len(v) > limit else ""))
        st.dataframe(v[["candidate_id", "formula", "horizon", "predictive", "novelty", "stability", "independence",
                        "complexity", "oos_ic", "net_top_quintile", "pareto_rank", "status"]].head(limit),
                     hide_index=True, width="stretch", height=320)
        if not v.empty:
            ids = v["candidate_id"].head(limit).tolist()
            flabel = dict(zip(v["candidate_id"], v["formula"].fillna("")))
            cid = st.selectbox("Inspect candidate", ids, format_func=lambda i: f"{i} · {flabel.get(i, '')[:90]}")
            cd = store.candidate(db, cid)
            m = store.candidate_metrics(db, cid)
            st.markdown(state_badge(cd["status"]), unsafe_allow_html=True)
            st.markdown(f"#### `{cd['formula']}`")
            st.caption(f"canonical: `{cd['sexpr']}@{cd['horizon']}` · horizon {cd['horizon']} sessions · "
                       f"{cd['n_nodes']} nodes · depth {cd['depth']} · origin {cd['origin']} · generation "
                       f"{cd['generation']} · run {cd['run_id']}")
            l, r = st.columns([1, 1.2])
            with l:
                try:
                    st.graphviz_chart(tree_dot(parse_expression(cd["sexpr"]).root), width="stretch")
                except Exception as e:
                    st.caption(f"tree unavailable: {e}")
                ob = pd.DataFrame({"objective": ["predictive (OOS t)", "novelty", "stability", "simplicity",
                                                 "independence"],
                                   "value": [cd["predictive"], cd["novelty"], cd["stability"], cd["simplicity"],
                                             cd["independence"]]})
                st.dataframe(ob, hide_index=True, width="stretch")
            with r:
                if m:
                    c2 = st.columns(4)
                    c2[0].metric("OOS IC", fmt(m.get("oos_ic"), 4))
                    c2[1].metric("In-sample IC", fmt(m.get("ic_insample"), 4))
                    c2[2].metric("Incremental OOS IC", fmt(m.get("incremental_oos_ic"), 4))
                    c2[3].metric("Net top quintile", ui.pct(m.get("net_top_quintile"), 2))
                    yr = m.get("ic_by_year") or {}
                    d = m.get("direction") or 1
                    st.plotly_chart(charts.bar_chart(list(yr), [d * (x or 0) for x in yr.values()],
                                                     "Signed IC by year (discovery period)", 220, ".3f"),
                                    width="stretch")
                    hz = m.get("ic_by_horizon") or {}
                    sz = m.get("ic_by_size") or {}
                    rg = m.get("ic_by_regime") or {}
                    cc = st.columns(3)
                    cc[0].plotly_chart(charts.bar_chart([f"{k}d" for k in hz], list(hz.values()), "IC by horizon",
                                                        200, ".3f"), width="stretch")
                    cc[1].plotly_chart(charts.bar_chart(list(sz), list(sz.values()), "IC by size", 200, ".3f"),
                                       width="stretch")
                    cc[2].plotly_chart(charts.bar_chart(["hi-vol", "lo-vol", "bull", "bear"],
                                                        [rg.get(k) for k in ("hivol_1", "hivol_0", "bull_1", "bull_0")],
                                                        "IC by regime", 200, ".3f"), width="stretch")
                    corr = m.get("corr_existing") or {}
                    st.caption("Rank correlation with existing signals: " + " · ".join(
                        f"{k} {fmt(x, 2)}" for k, x in corr.items()))
            with st.expander("Lineage, lifecycle and events"):
                mu = store.q(db, "SELECT parent_id, mutation_type FROM candidate_mutations WHERE child_id = ?", [cid])
                xo = store.q(db, "SELECT parent_a, parent_b, detail FROM candidate_crossovers WHERE child_id = ?", [cid])
                if not mu.empty:
                    st.write("Mutation of", mu.to_dict("records"))
                if not xo.empty:
                    st.write("Crossover of", xo.to_dict("records"))
                ev = store.q(db, "SELECT created_at, kind, actor, payload_json FROM discovery_events WHERE "
                                 "candidate_id = ? ORDER BY created_at", [cid])
                st.dataframe(ev, hide_index=True, width="stretch")
                st.markdown("**Human lifecycle actions** (paper trading / live consideration require a named approver "
                            "and a passed validation incl. holdout)")
                c3 = st.columns([2, 2, 3, 1])
                newst = c3[0].selectbox("New status", ["paper_trading", "approved_for_live_consideration", "retired"],
                                        key="lc_new")
                who = c3[1].text_input("Your name (approver)", key="lc_who")
                why = c3[2].text_input("Reason", key="lc_why")
                if c3[3].button("Apply"):
                    try:
                        store.set_status(db, cid, newst, who, why)
                        st.success(f"{cid} → {newst}")
                    except LifecycleError as e:
                        st.error(str(e))
            comp = st.multiselect("Compare candidates (up to 4)", ids, max_selections=4)
            if comp:
                cmp = v.set_index("candidate_id").loc[comp, ["formula", "horizon", "predictive", "novelty",
                                                              "stability", "independence", "complexity", "oos_ic",
                                                              "incremental_oos_ic", "net_top_quintile", "status"]]
                st.dataframe(cmp, width="stretch")
                fps = store.q(db, "SELECT candidate_id, fingerprint_json FROM candidate_fingerprints WHERE candidate_id "
                                  f"IN ({','.join('?' * len(comp))})", comp)
                if not fps.empty:
                    fig = go.Figure()
                    for i, rr in enumerate(fps.itertuples()):
                        fig.add_trace(go.Bar(x=FP_NAMES, y=json.loads(rr.fingerprint_json), name=rr.candidate_id[-12:],
                                             marker=dict(color=charts.S(i), line=dict(width=0))))
                    fig.update_layout(barmode="group")
                    st.plotly_chart(charts.base_layout(fig, "Behavioural fingerprints", 300), width="stretch")

# =================================================================== E. novelty archive
with tabs[4]:
    ar = qq("""SELECT a.candidate_id, a.archive_type, a.niche, a.quality, a.novelty, a.generation, c.formula,
                      c.status, c.predictive, c.duplicate_of, f.fingerprint_json
               FROM novelty_archive a JOIN candidate_signals c USING (candidate_id)
               JOIN candidate_fingerprints f USING (candidate_id) WHERE NOT a.is_null""")
    if ar.empty:
        ui.empty_state("The archive is empty.", "Run a discovery – unusual candidates are archived even when they are "
                       "not profitable.")
    else:
        u = ar.drop_duplicates("candidate_id").reset_index(drop=True)
        X = np.array([json.loads(s) for s in u["fingerprint_json"]], dtype=float)
        X = np.nan_to_num(X - X.mean(0))
        _, _, vt = np.linalg.svd(X, full_matrices=False)
        P = X @ vt[:2].T
        u["pc1"], u["pc2"] = P[:, 0], P[:, 1]

        def cls(s):
            if s in ("validation_passed", "paper_trading", "approved_for_live_consideration"):
                return "Statistically validated"
            if s == "validation_failed":
                return "Failed"
            if s == "retired":
                return "Retired / redundant"
            if s in ("interesting", "under_validation"):
                return "Interesting – unvalidated"
            return "Novel – unvalidated"
        u["class"] = u["status"].map(cls)
        style = {"Statistically validated": (ui.STATUS_COLORS["good"], "diamond"),
                 "Interesting – unvalidated": (ui.STATUS_COLORS["warning"], "triangle-up"),
                 "Novel – unvalidated": (charts.S(0), "circle"),
                 "Failed": (ui.STATUS_COLORS["critical"], "x"),
                 "Retired / redundant": ("#898781", "square")}
        fig = go.Figure()
        for k, (col, sym) in style.items():
            g = u[u["class"] == k]
            if g.empty:
                continue
            fig.add_trace(go.Scatter(x=g["pc1"], y=g["pc2"], mode="markers", name=f"{k} ({len(g)})",
                                     marker=dict(size=10, color=col, symbol=sym, line=dict(width=2, color="rgba(0,0,0,0.35)")),
                                     text=g["formula"].str[:80] + "<br>OOS t " + g["predictive"].round(2).astype(str),
                                     hovertemplate="%{text}<extra>" + k + "</extra>"))
        fig.update_layout(hovermode="closest")
        fig.update_xaxes(title="behaviour axis 1 (PCA of fingerprints)")
        fig.update_yaxes(title="behaviour axis 2")
        st.plotly_chart(charts.base_layout(fig, "Behavioural map of archived discoveries", 460), width="stretch")
        st.caption("Position = what the signal does (correlations, horizon/size/regime profile, return shape), not what "
                   "its formula looks like. Symbol + colour encode validation state; being archived means "
                   "'behaves unusually', never 'works'.")
        el = ar[ar["archive_type"] == "map_elites"].sort_values("quality").drop_duplicates("niche", keep="last")
        if not el.empty:
            grid = np.full((9, 9), np.nan)
            txt = np.full((9, 9), "", dtype=object)
            for rr in el.itertuples():
                n = [int(x) for x in rr.niche]
                i, j = n[0] * 3 + n[1], n[2] * 3 + n[3]
                if not np.isfinite(grid[i, j]) or rr.quality > grid[i, j]:
                    grid[i, j] = rr.quality
                    txt[i, j] = f"{rr.formula[:60]}<br>{niche_label(tuple(n))}"
            ylab = [f"{NICHE_LABELS[0][a]} / {NICHE_LABELS[1][b]}" for a in range(3) for b in range(3)]
            xlab = [f"{NICHE_LABELS[2][a]} / {NICHE_LABELS[3][b]}" for a in range(3) for b in range(3)]
            c = charts.CHROME[charts.theme()]
            hm = go.Figure(go.Heatmap(z=grid, x=xlab, y=ylab, text=txt, colorscale=[[0, c["mid"]], [1, charts.S(0)]],
                                      xgap=2, ygap=2, hovertemplate="%{text}<br>best OOS t %{z:.2f}<extra></extra>",
                                      colorbar=dict(title="OOS t")))
            hm.update_layout(hovermode="closest")
            st.plotly_chart(charts.base_layout(hm, f"MAP-Elites: best candidate per behavioural niche "
                                                   f"({len(el)} of 243 niches filled; regime axis collapsed)", 480,
                                               legend=False), width="stretch")
        st.dataframe(u[["candidate_id", "formula", "class", "archive_type", "novelty", "predictive", "generation"]]
                     .sort_values("novelty", ascending=False), hide_index=True, width="stretch")

# =================================================================== F. validation centre
with tabs[5]:
    tr = store.trial_counts(db)
    st.caption(f"Search size for multiple-testing corrections: **{tr['sade_scored']:,}** scored S-ADE candidates"
               + (f" ({tr['sade_scored_deleted']:,} from deleted runs no longer counted)"
                  if tr["sade_scored_deleted"] else "")
               + f" + **{tr['hypothesis_trials']:,}** AI-Research-Lab hypothesis trials = **{tr['total']:,}** trials.")
    pool = cands[cands["status"].isin(["interesting", "novelty_archived", "evaluated", "under_validation",
                                       "validation_failed", "validation_passed"]) & cands["valid"]
                 & cands["duplicate_of"].isna()].sort_values("predictive", ascending=False) if not cands.empty else cands
    if pool.empty:
        ui.empty_state("No candidates available for validation yet.")
    else:
        with st.expander("Bulk validation: top N by OOS t"):
            st.caption("Runs the same stages 1–8 on each candidate, one by one, best OOS t first. Every scored "
                       "candidate already counts as a trial, so validating more does not loosen the corrections. "
                       "Each candidate takes four backtests and a permutation test (about 30 s each on the demo "
                       "data). The holdout is never run here.")
            bruns =["__all__"] + (real_runs["run_id"].tolist() if not real_runs.empty else [])
            brun = st.selectbox("Run", bruns, key="bulk_run",
                                format_func=lambda r: "All runs" if r == "__all__" else r)
            b = st.columns(2)
            bskip = b[0].checkbox("Skip already validated", value=True, key="bulk_skip")
            bdedup = b[1].checkbox("Skip near-duplicates", value=True, key="bulk_dedup",
                                   help="Leave out a candidate whose signal is rank-correlated above the threshold "
                                        "with one already in the batch (e.g. one signal at several horizons).")
            b = st.columns([1, 2])
            bn = int(b[0].number_input("N", min_value=1, max_value=100, value=10, key="bulk_n"))
            bcorr = b[1].slider("Near-duplicate when |ρ| above", 0.5, 0.99, 0.9, 0.01, key="bulk_corr",
                                disabled=not bdedup)
            bc = st.columns([2, 1, 1])
            bwho = bc[0].text_input("Your name", key="bulk_who")
            do_preview = bc[1].button("Preview batch")
            do_run = bc[2].button("Validate batch", type="primary")
            if do_preview or do_run:
                from stochastic_discovery.validation.batch import select_batch, validate_batch
                with st.spinner("Selecting candidates…"):
                    from stochastic_discovery.validation.batch import candidate_pool
                    sel = select_batch(db, dataset(), bn, bskip, bcorr if bdedup else None,
                                       pool=candidate_pool(db, None if brun == "__all__" else brun))
                if sel.chosen.empty:
                    st.info("No candidates left to validate with these settings.")
                else:
                    st.markdown(f"**{len(sel.chosen)} candidate(s) selected**"
                                + (f" · {len(sel.skipped)} skipped on the way" if sel.skipped else ""))
                    st.dataframe(sel.chosen[["candidate_id", "formula", "horizon", "predictive", "status",
                                             "n_attempts"]].rename(columns={"predictive": "OOS t",
                                                                            "n_attempts": "attempts"}),
                                 hide_index=True, width="stretch")
                    if sel.skipped:
                        with st.expander(f"Skipped ({len(sel.skipped)})"):
                            st.dataframe(pd.DataFrame(sel.skipped), hide_index=True, width="stretch")
                if do_run and not sel.chosen.empty:
                    bar = st.progress(0.0, text="Starting…")
                    live = st.empty()
                    done = []

                    def _row(r):
                        done.append(r)
                        live.dataframe(pd.DataFrame(done)[["formula", "horizon", "oos_t", "passed",
                                                           "failed_stages", "error", "seconds"]],
                                       hide_index=True, width="stretch")

                    res = validate_batch(db, sel.chosen["candidate_id"].tolist(), dataset(), bwho or "user",
                                         state.strategy_cfg(),
                                         progress=lambda f, m: bar.progress(min(f, 1.0), text=m), on_result=_row)
                    st.session_state["bulk_last"] = res
            res = st.session_state.get("bulk_last")
            if res is not None and not res.empty:
                n_ok, n_err = int(res["passed"].sum()), int(res["error"].notna().sum())
                msg = (f"Last batch: {n_ok} of {len(res)} passed stages 1–8"
                       + (f", {n_err} errored" if n_err else "") + ".")
                (st.success if n_ok else st.warning)(msg + (" Choose one passer below for the holdout."
                                                            if n_ok else ""))
                fails = res.loc[~res["passed"] & res["error"].isna(), "failed_stages"].str.split(", ").explode()
                if not fails.empty:
                    st.caption("Failures by stage: " + " · ".join(f"{k} {v}" for k, v in
                                                                  fails.value_counts().items()))
                st.dataframe(res, hide_index=True, width="stretch")
        st.markdown("**Choose a candidate**")
        vpool, vlimit = candidate_filters("val", pool)
        if vpool.empty:
            st.info("No candidate matches this run / search.")
        else:
            if len(vpool) > vlimit:
                st.caption(f"{len(vpool):,} candidates match · listing the first {vlimit:,}; narrow by run or search, "
                           f"change the sort, or raise the list size to reach the rest.")
            ids = vpool["candidate_id"].head(vlimit).tolist()
            vlab = {r.candidate_id: f"{r.status} · t {r.predictive:.2f} · {str(r.formula)[:80]}"
                    for r in vpool.head(vlimit).itertuples()}
            cid = st.selectbox("Candidate", ids, key="val_cid", format_func=lambda i: vlab.get(i, i))
            c = st.columns([2, 1, 1, 1])
            who = c[0].text_input("Your name", key="val_who")
            if c[1].button("Run validation (stages 1–8)", type="primary"):
                from stochastic_discovery.validation.pipeline import validate_candidate
                bar = st.progress(0.0)
                try:
                    rep = validate_candidate(db, cid, dataset(), who or "user", state.strategy_cfg(),
                                             progress=lambda f: bar.progress(min(f, 1.0)))
                    if rep.passed:
                        st.success("All pre-holdout stages passed – the one-shot holdout is unlocked.")
                    else:
                        st.warning("Failed: " + ", ".join(rep.failed))
                except Exception as e:
                    st.error(str(e))
            confirm = c[2].checkbox("I authorise the one-shot holdout", key="val_ok")
            if c[3].button("Run holdout", disabled=not confirm):
                from stochastic_discovery.validation.pipeline import run_holdout
                try:
                    res = run_holdout(db, cid, dataset(), who, state.strategy_cfg())
                    if res["passed"]:
                        st.success("Holdout passed: " + res["reason"])
                    else:
                        st.error("Holdout failed: " + res["reason"])
                except PermissionError as e:
                    st.error(str(e))
            vr = store.q(db, "SELECT attempt, stage, passed, required, reason, details_json, created_at FROM "
                             "validation_results WHERE candidate_id = ? ORDER BY attempt, created_at", [cid])
            if vr.empty:
                st.caption("Not validated yet.")
            else:
                last = vr[vr["attempt"] == vr["attempt"].max()]
                st.markdown(f"**Attempt {int(last['attempt'].iloc[0])}**")
                for rr in last.itertuples():
                    icon = "✓" if rr.passed else "✕"
                    st.markdown(f"{icon} **{rr.stage}** — {rr.reason}")
                with st.expander("Stage details (walk-forward folds, DSR, multiple testing, cost stress, holdout)"):
                    for rr in last.itertuples():
                        st.markdown(f"**{rr.stage}**")
                        st.json(json.loads(rr.details_json), expanded=False)
            with st.expander("Explanation report"):
                from stochastic_discovery.integration.ai_adapter import factual_report
                from stochastic_discovery.integration.variable_registry import SPEC_BY_NAME
                cd = store.candidate(db, cid)
                vd = {k: json.loads(s) for k, s in zip(vr["stage"], vr["details_json"])} if not vr.empty else None
                ev = store.q(db, "SELECT payload_json FROM discovery_events WHERE candidate_id = ? AND kind = "
                                 "'llm_explanation' ORDER BY created_at DESC LIMIT 1", [cid])
                llm = json.loads(ev["payload_json"][0]) if not ev.empty else None
                st.json(factual_report(cd, store.candidate_metrics(db, cid), vd,
                                       {k: s.description for k, s in SPEC_BY_NAME.items()}, llm), expanded=True)
                from ai_research.generator import llm_available
                if st.button("Ask Claude for an interpretation (speculative)", disabled=not llm_available()):
                    from stochastic_discovery.integration.ai_adapter import llm_interpret
                    try:
                        llm_interpret(db, cid, who or "user")
                        st.rerun()
                    except Exception as e:
                        st.error(str(e))
                if not llm_available():
                    st.caption("Set ANTHROPIC_API_KEY to enable LLM interpretation. The LLM can never change validation "
                               "results or statuses.")
            sel = st.multiselect("Correlation matrix: candidates", ids, ids[:5], max_selections=12, key="corr_ids")
            if sel:
                try:
                    from stochastic_discovery.expressions.evaluator import evaluate
                    ds = dataset()
                    rows = ds.discovery_eval_rows()
                    cols = {"SUE": ds.refs["SUE"][rows], "EAR": ds.refs["EAR"][rows], "Composite": ds.refs["composite"][rows]}
                    pl = pool.set_index("candidate_id")
                    for i in sel:
                        cols[i[-10:]] = evaluate(parse_expression(pl.loc[i, "sexpr"], int(pl.loc[i, "horizon"])),
                                                 ds.ctx)[rows]
                    st.plotly_chart(charts.heatmap(pd.DataFrame(cols).corr(method="spearman"),
                                                   "Rank correlation (discovery period)", 420), width="stretch")
                except Exception as e:
                    st.caption(f"Correlation matrix unavailable: {e}")

    st.markdown("---")
    st.markdown("### Null experiments – is the search finding structure or luck?")
    from stochastic_discovery.validation.null_experiments import NULL_KINDS
    c = st.columns([2, 1, 1, 1])
    nk = c[0].selectbox("Null construction", list(NULL_KINDS))
    nseed = c[1].number_input("Seed", 0, 10_000, 0)
    npop = c[2].number_input("Population", 10, 500, 60)
    ngen = c[3].number_input("Generations", 1, 50, 5)
    st.caption(f"**{NULL_KINDS[nk][0]}** Limitation: {NULL_KINDS[nk][1]}")
    nvs = st.checkbox("Use validation-guided elitism (N = 10, keep 3) – match real runs that use it", value=False,
                      key="null_vs")
    if st.button("Launch null experiment (background)"):
        from stochastic_discovery.runner import launch_background
        ncfg = mode_preset("evolutionary", population_size=int(npop), generations=int(ngen), seed_from_archive=False,
                           validation_selection=nvs)
        launch_background(db, ncfg, state.data_mode() == "DEMO", null_kind=nk, null_seed=int(nseed))
        st.success("Null experiment started – results appear below when it finishes.")
    ne = qq("SELECT kind, run_id, created_at, summary_json FROM null_experiments ORDER BY created_at DESC")
    if ne.empty:
        st.caption("No null experiments yet. At least 3 are required before any candidate can pass the "
                   "multiple-testing stage.")
    else:
        rows = []
        for rr in ne.itertuples():
            s = json.loads(rr.summary_json)
            rows.append({"kind": rr.kind, "run_id": rr.run_id, "max OOS t": s.get("max_predictive"),
                         "share t>2": s.get("share_t_above_2"), "scored": s.get("n_scored"),
                         "interesting": s.get("n_interesting"),
                         "pass statistical validation": s.get("n_pass_statistical_validation")})
        nd = pd.DataFrame(rows)
        st.dataframe(nd, hide_index=True, width="stretch")
        rm = []
        for s in real_runs.get("summary_json", pd.Series(dtype=str)).dropna():
            b = json.loads(s).get("best") or []
            if b:
                rm.append(max(x["predictive"] for x in b))
        fig = go.Figure()
        fig.add_trace(go.Box(y=nd["max OOS t"], name="null searches", marker=dict(color=charts.S(1)),
                             boxpoints="all", jitter=0.4))
        if rm:
            fig.add_trace(go.Box(y=rm, name="real searches", marker=dict(color=charts.S(0)), boxpoints="all",
                                 jitter=0.4))
        st.plotly_chart(charts.base_layout(fig, "Best OOS t found per search: null vs real", 300), width="stretch")

# =================================================================== G. discovery history
with tabs[6]:
    if not runs.empty:
        with st.expander("Delete a run"):
            st.caption("Permanently removes a run's candidates and everything recorded about them: trees, "
                       "evaluations, lineage, archive entries and validation results. The run's candidates **stop "
                       "counting as trials** and leave the multiple-testing corrections, so later validation gets "
                       "easier – delete runs because they are redundant or obsolete, not because their results "
                       "were disappointing. Null-search results are kept. Runs that are active, or whose "
                       "candidates used the holdout or reached paper trading, cannot be deleted.")
            n_by_run = qq("SELECT run_id, COUNT(*) AS n FROM candidate_signals GROUP BY run_id").set_index("run_id")["n"]
            rlist = runs.assign(n_candidates=runs["run_id"].map(n_by_run).fillna(0).astype(int))
            st.dataframe(rlist[["run_id", "mode", "is_null", "null_kind", "status", "started_at", "generations_done",
                                "n_candidates"]], hide_index=True, width="stretch")
            del_run = st.selectbox("Run to delete", rlist["run_id"].tolist(), key="del_run",
                                   format_func=lambda r: f"{r} · " + ("null · " if bool(
                                       rlist.set_index("run_id").loc[r, "is_null"]) else "")
                                   + f"{rlist.set_index('run_id').loc[r, 'status']} · "
                                   + f"{rlist.set_index('run_id').loc[r, 'n_candidates']} candidates")
            from stochastic_discovery.registry.deletion import DeletionError, delete_run
            from stochastic_discovery.registry.deletion import preview as deletion_preview
            pv = deletion_preview(db, del_run)
            if pv.get("exists"):
                st.markdown(f"Deletes **{pv['n_generated']:,}** candidates ({pv['n_scored']:,} scored, "
                            f"{pv['n_validated']:,} validated).")
            for bl in pv["blockers"]:
                st.error(bl)
            dc = st.columns([2, 2])
            del_who = dc[0].text_input("Your name", key="del_who")
            del_why = dc[1].text_input("Reason (optional)", key="del_why")
            del_ok = st.checkbox(f"I understand this permanently deletes run {del_run} and cannot be undone",
                                 key=f"del_ok_{del_run}")
            if st.button("Delete run", type="primary", disabled=bool(pv["blockers"]) or not del_ok or not del_who.strip(),
                         key="del_btn"):
                try:
                    removed = delete_run(db, del_run, del_who, del_why)
                    st.session_state["del_msg"] = (f"Deleted run {del_run}: {removed.get('candidate_signals', 0):,} "
                                                   f"candidates removed and no longer counted as trials.")
                    st.rerun()
                except DeletionError as e:
                    st.error(str(e))
            if st.session_state.get("del_msg"):
                st.success(st.session_state.pop("del_msg"))
    if cands.empty:
        ui.empty_state("No history yet.")
    else:
        cid = st.text_input("Candidate id", cands.sort_values("predictive", ascending=False)["candidate_id"].iloc[0])
        cd = store.candidate(db, cid)
        if cd is None:
            st.warning("Unknown candidate id.")
        else:
            st.markdown(f"`{cd['formula']}` — " + state_badge(cd["status"]), unsafe_allow_html=True)
            lines = ['digraph L { rankdir=BT; bgcolor="transparent"; node [shape=box, style="rounded", fontsize=10, '
                     'fontname="Helvetica", color="#898781", fontcolor="#898781"]; edge [color="#898781", fontsize=9, '
                     'fontcolor="#898781"];']
            seen, frontier = set(), [cid]
            for _ in range(6):
                nxt = []
                for x in frontier:
                    if x in seen:
                        continue
                    seen.add(x)
                    r = store.candidate(db, x)
                    if r is None:
                        continue
                    lbl = (r["formula"] or "")[:40].replace('"', "'")
                    lines.append(f'"{x}" [label="g{r["generation"]} · {r["origin"]}\\n{lbl}\\nt {fmt(r["predictive"], 2)}"];')
                    for p in store.q(db, "SELECT parent_id, mutation_type FROM candidate_mutations WHERE child_id = ?",
                                     [x]).itertuples():
                        lines.append(f'"{p.parent_id}" -> "{x}" [label="{p.mutation_type}"];')
                        nxt.append(p.parent_id)
                    for p in store.q(db, "SELECT parent_a, parent_b FROM candidate_crossovers WHERE child_id = ?",
                                     [x]).itertuples():
                        lines.append(f'"{p.parent_a}" -> "{x}" [label="crossover"];')
                        lines.append(f'"{p.parent_b}" -> "{x}" [style=dashed];')
                        nxt += [p.parent_a, p.parent_b]
                frontier = nxt
            lines.append("}")
            st.graphviz_chart("\n".join(lines), width="stretch")
            g = store.q(db, "SELECT generation, survivors_json FROM candidate_generations WHERE run_id = ? ORDER BY "
                            "generation", [cd["run_id"]])
            alive = [int(r.generation) for r in g.itertuples() if cid in json.loads(r.survivors_json or "[]")]
            if alive:
                last = max(alive)
                end = int(g["generation"].max())
                st.markdown(f"Created in generation **{cd['generation']}** ({cd['origin']}); in the surviving "
                            f"population in generations {alive}. " + ("Survived to the end of the run." if last == end
                                                                      else f"Eliminated after generation {last} "
                                                                           "(out-competed on the Pareto front / "
                                                                           "novelty slots)."))
            else:
                st.markdown(f"Created in generation **{cd['generation']}**; never entered the surviving population "
                            f"({cd.get('retirement_reason') or 'dominated on every objective or invalid'}).")
            st.dataframe(store.q(db, "SELECT created_at, kind, actor, payload_json FROM discovery_events WHERE "
                                     "candidate_id = ? ORDER BY created_at", [cid]), hide_index=True, width="stretch")
            st.dataframe(store.q(db, "SELECT attempt, stage, passed, reason, created_at FROM validation_results WHERE "
                                     "candidate_id = ? ORDER BY created_at", [cid]), hide_index=True, width="stretch")

# =================================================================== H. registries
with tabs[7]:
    st.markdown("**Variable registry** (only variables that exist in this database; ≥ 20 % coverage)")
    try:
        ds = dataset()
        st.dataframe(ds.coverage, hide_index=True, width="stretch")
        if ds.meta.get("dropped_low_coverage"):
            st.caption("Excluded for low coverage: " + ", ".join(ds.meta["dropped_low_coverage"]))
    except Exception as e:
        st.caption(f"dataset unavailable: {e}")
    st.markdown("**Operator library**")
    st.dataframe(pd.DataFrame(operator_table()), hide_index=True, width="stretch")
