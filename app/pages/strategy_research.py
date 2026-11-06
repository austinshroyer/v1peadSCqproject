from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

from ai_research.experiment_ledger import record_experiment
from app.components import charts, state, ui
from app.components.config_form import strategy_form
from backtesting.engine import BacktestEngine, list_runs, load_run
from backtesting.metrics import annual_returns, bucket_performance, yearly_profit_share
from backtesting.validation import (acceptance_criteria, cost_stress, sensitivity, signal_variants,
                                    walk_forward)
from config.settings import StrategyConfig
from core.signals import load_calendar

ui.header("Strategy Research", "Configure, backtest, validate and compare the PEAD strategy")
db = state.db_path()
cfg = state.strategy_cfg()
try:
    cal = load_calendar(db, cfg.ear_benchmark)
except Exception as e:
    ui.empty_state(f"No price history: {e}", "Collect data in Settings & Data or switch to DEMO.")
    st.stop()
hist = cal.sessions[: cal.n_historical]
first, last = hist[0].date(), hist[-1].date()

tabs = st.tabs(["Configure & run", "Results", "Compare runs", "Signal variants", "Cost stress", "Sensitivity",
                "Walk-forward", "Acceptance"])

# --------------------------------------------------------------------------
with tabs[0]:
    new = strategy_form(cfg, "research_form")
    if new is not None:
        state.set_strategy_cfg(new)
        cfg = new
        st.success("Parameters applied (also used by Market & Earnings and new paper accounts).")
    st.markdown("**Backtest window**")
    c1, c2, c3 = st.columns([1, 1, 2])
    default_start = max(first, (pd.Timestamp(last) - pd.DateOffset(years=12)).date())
    start = c1.date_input("Start", default_start, min_value=first, max_value=last)
    end = c2.date_input("End", last, min_value=first, max_value=last)
    name = c3.text_input("Run name", f"{cfg.signal_mode} {start}→{end}")
    if st.button("▶ Run backtest", type="primary"):
        bar = st.progress(0.0, "Running chronological simulation…")
        try:
            res = BacktestEngine(db, cfg, state.signals(cfg), cal).run(start, end, name=name,
                                                                        progress_cb=lambda f: bar.progress(min(f, 1.0)))
            record_experiment(db, None, "backtest", "PEAD composite", cfg.to_dict(),
                              {k: res.metrics.get(k) for k in ("sharpe", "cagr", "max_drawdown", "n_trades")},
                              None, "recorded", res.start, res.end, res.run_id, data_mode=res.data_mode)
            st.session_state["sel_run"] = res.run_id
            bar.progress(1.0, f"Done in {res.duration_sec:.1f}s – see Results.")
            st.success(f"Backtest **{res.run_id}** complete: CAGR {ui.pct(res.metrics.get('cagr'))}, "
                       f"Sharpe {ui.num(res.metrics.get('sharpe'))}, {res.metrics.get('n_trades', 0)} trades.")
        except Exception as e:
            st.error(f"Backtest failed: {e}")
    st.caption("Every backtest is recorded in the experiment ledger (trial counting for the Deflated Sharpe Ratio).")

# --------------------------------------------------------------------------
runs = list_runs(db)
with tabs[1]:
    if runs.empty:
        ui.empty_state("No backtests yet.", "Run one on the first tab.")
    else:
        labels = (runs["name"] + " · " + runs["kind"] + " · " + runs["run_id"]).tolist()
        plain = runs.index[runs["kind"] == "backtest"].tolist()
        default = plain[0] if plain else 0
        if st.session_state.get("sel_run") in runs["run_id"].tolist():
            default = runs["run_id"].tolist().index(st.session_state["sel_run"])
        pick = st.selectbox("Run", labels, index=default)
        rid = runs.iloc[labels.index(pick)]["run_id"]
        r = load_run(db, rid)
        m, e, t = r["metrics"], r["equity"], r["trades"]
        for cv in r["caveats"]:
            st.warning(cv, icon="⚠️")
        st.caption(f"Kind: {r['kind']} · data: {r['data_mode']} · {r['start_date']} → {r['end_date']} · "
                   f"config {r['config_hash']}")
        c = st.columns(6)
        c[0].metric("CAGR net / gross", f"{ui.pct(m.get('cagr'))} / {ui.pct(m.get('gross_cagr'))}")
        c[1].metric("Sharpe net / gross", f"{ui.num(m.get('sharpe'))} / {ui.num(m.get('gross_sharpe'))}")
        c[2].metric("Max drawdown", ui.pct(m.get("max_drawdown")))
        c[3].metric("Ann. volatility", ui.pct(m.get("ann_vol")))
        c[4].metric("Total return", ui.pct(m.get("total_return")))
        c[5].metric("Excess CAGR vs IWM", ui.pct(m.get("excess_cagr"), 1, True))
        c = st.columns(6)
        c[0].metric("Trades", m.get("n_trades", 0))
        c[1].metric("Hit rate", ui.pct(m.get("hit_rate")))
        c[2].metric("Avg trade (net)", ui.pct(m.get("avg_trade_return"), 2))
        c[3].metric("Avg holding (sessions)", ui.num(m.get("avg_holding_days"), 1))
        c[4].metric("Avg positions / exposure", f"{ui.num(m.get('avg_positions'), 1)} / {ui.pct(m.get('avg_exposure'), 0)}")
        c[5].metric("Turnover / costs", f"{ui.num(m.get('annual_turnover'), 1)}× / {ui.big_money(m.get('total_costs'))}")
        st.plotly_chart(charts.equity_chart({"Strategy (net)": e["equity"], "IWM": e["benchmark"],
                                             "Strategy (gross)": e["gross_equity"]}, "Strategy vs IWM · net vs gross"),
                        width="stretch")
        c1, c2 = st.columns(2)
        c1.plotly_chart(charts.drawdown_chart(e["equity"], height=240), width="stretch")
        pos = e["n_positions"]
        fig = charts.base_layout(charts.go.Figure(charts.go.Scatter(x=pos.index, y=pos, mode="lines",
                                 line=dict(width=2, color=charts.S(0)), name="positions")), "Open positions", 240,
                                 legend=False)
        fig.add_hline(y=cfg.min_holdings_hint, line=dict(dash="dot", width=1, color=charts.CHROME[charts.theme()]["muted"]),
                      annotation=dict(text="~15 (below → mostly cash)", font=dict(size=10)))
        c2.plotly_chart(fig, width="stretch")
        ann = annual_returns(e["equity"], e["benchmark"])
        c1, c2 = st.columns([1.3, 1])
        c1.plotly_chart(charts.grouped_bars(ann.reset_index().rename(columns={"strategy": "Strategy", "benchmark": "IWM"}),
                                            "year", ["Strategy", "IWM"], "Annual returns", 280, ".0%"), width="stretch")
        share = yearly_profit_share(t)
        tab = ann.copy()
        tab["share_of_profit"] = share.reindex(tab.index)
        c2.dataframe(tab.style.format("{:.1%}"), width="stretch", height=280)
        if not t.empty:
            b = bucket_performance(t)
            c1, c2 = st.columns(2)
            c1.markdown("**Performance by market-cap bucket (at entry)**")
            c1.dataframe(b.style.format({"net_pnl": "${:,.0f}", "avg_return": "{:.2%}", "hit_rate": "{:.0%}",
                                         "avg_excess": "{:.2%}"}), width="stretch")
            c2.markdown("**Exit reasons**")
            c2.dataframe(t.groupby("exit_reason").agg(n=("net_pnl", "size"), avg_return=("net_return", "mean"))
                         .style.format({"avg_return": "{:.2%}"}), width="stretch")
            st.plotly_chart(charts.histogram(t["net_return"], "Trade net return distribution", 240, ".0%"), width="stretch")
            st.markdown("**Trade log**")
            f1, f2 = st.columns(2)
            tk = f1.text_input("Filter ticker", key="trade_tk").upper()
            rs = f2.multiselect("Exit reason", sorted(t["exit_reason"].unique()))
            tv = t
            if tk:
                tv = tv[tv["ticker"].str.contains(tk)]
            if rs:
                tv = tv[tv["exit_reason"].isin(rs)]
            st.dataframe(tv.drop(columns=["run_id"]), hide_index=True, width="stretch", height=360,
                         column_config={"net_return": st.column_config.NumberColumn(format="%.2f%%"),
                                        "entry_notional": st.column_config.NumberColumn(format="$%,.0f"),
                                        "net_pnl": st.column_config.NumberColumn(format="$%,.0f"),
                                        "market_cap": st.column_config.NumberColumn(format="$%,.0f")})
            st.download_button("Download trades CSV", tv.to_csv(index=False), f"{rid}_trades.csv", "text/csv")
        with st.expander("Configuration used"):
            st.json(r["config"])
        with st.expander("All metrics"):
            st.json(m)

# --------------------------------------------------------------------------
with tabs[2]:
    if runs.empty:
        st.caption("No runs to compare.")
    else:
        sel = st.multiselect("Runs to compare (max 6)", (runs["name"] + " · " + runs["run_id"]).tolist(),
                             max_selections=6)
        if sel:
            series, rows = {}, []
            for s_ in sel:
                rid = s_.split(" · ")[-1]
                r = load_run(db, rid)
                series[r["name"][:30]] = r["equity"]["equity"]
                rows.append({"run": r["name"], **{k: r["metrics"].get(k) for k in
                             ("cagr", "sharpe", "max_drawdown", "ann_vol", "n_trades", "hit_rate", "avg_positions",
                              "excess_cagr", "total_costs")}})
            st.plotly_chart(charts.equity_chart(series, "Equity comparison (indexed)"), width="stretch")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.dataframe(runs, hide_index=True, width="stretch", height=260)

# --------------------------------------------------------------------------
with tabs[3]:
    st.caption("Runs the same window with SUE-only, EAR-only and the composite (other parameters unchanged). "
               "Not saved to the run list; recorded in the experiment ledger.")
    c1, c2 = st.columns(2)
    vs = c1.date_input("Start", max(first, (pd.Timestamp(last) - pd.DateOffset(years=10)).date()), key="vs")
    ve = c2.date_input("End", last, key="ve")
    if st.button("Run variants"):
        with st.spinner("Running three backtests…"):
            out = signal_variants(db, cfg, vs, ve, cal)
        st.session_state["variants"] = {k: (v.equity, v.metrics) for k, v in out.items()}
        for k, v in out.items():
            record_experiment(db, None, "variant", k, cfg.replace(signal_mode=k).to_dict(),
                              {"sharpe": v.metrics.get("sharpe"), "cagr": v.metrics.get("cagr")}, None, "recorded", vs, ve)
    if "variants" in st.session_state:
        v = st.session_state["variants"]
        series = {k: e["equity"] for k, (e, _) in v.items()}
        series["IWM"] = next(iter(v.values()))[0]["benchmark"]
        st.plotly_chart(charts.equity_chart(series, "SUE-only vs EAR-only vs composite"), width="stretch")
        st.dataframe(pd.DataFrame({k: {m: mm.get(m) for m in ("cagr", "sharpe", "max_drawdown", "n_trades", "hit_rate",
                                                             "avg_trade_return", "avg_positions")}
                                   for k, (_, mm) in v.items()}).T, width="stretch")

with tabs[4]:
    st.caption("Re-runs the backtest at 1×, 1.5× and 2× the estimated transaction costs.")
    c1, c2 = st.columns(2)
    cs_s = c1.date_input("Start", max(first, (pd.Timestamp(last) - pd.DateOffset(years=10)).date()), key="cs")
    cs_e = c2.date_input("End", last, key="ce")
    if st.button("Run cost stress test"):
        with st.spinner("Running 3 backtests…"):
            st.session_state["stress"] = cost_stress(db, cfg, cs_s, cs_e, signals=state.signals(cfg), cal=cal)
        s = st.session_state["stress"]
        record_experiment(db, None, "cost_stress", "PEAD composite", cfg.to_dict(),
                          s.drop(columns=["equity"]).to_dict("records"), None, "recorded", cs_s, cs_e)
    if "stress" in st.session_state:
        s = st.session_state["stress"]
        st.plotly_chart(charts.equity_chart({f"{m:g}× costs": e for m, e in zip(s["cost_multiplier"], s["equity"])},
                                            "Equity under cost stress"), width="stretch")
        st.dataframe(s.drop(columns=["equity"]).style.format({"cagr": "{:.2%}", "sharpe": "{:.2f}", "total_return": "{:.1%}",
                                                             "max_drawdown": "{:.1%}", "total_costs": "${:,.0f}"}),
                     hide_index=True, width="stretch")

with tabs[5]:
    params = {"entry_percentile": [0.7, 0.8, 0.9, 0.95], "holding_days": [20, 40, 60, 90],
              "sue_weight": [0.0, 0.25, 0.5, 0.75, 1.0], "standardization_window_days": [45, 90, 180],
              "max_position_weight": [0.02, 0.04, 0.06], "min_adv_dollars": [250_000, 500_000, 1_000_000]}
    p = st.selectbox("Parameter", list(params))
    vals = st.text_input("Values (comma separated)", ",".join(str(v) for v in params[p]))
    c1, c2 = st.columns(2)
    ss = c1.date_input("Start", max(first, (pd.Timestamp(last) - pd.DateOffset(years=10)).date()), key="ss")
    se = c2.date_input("End", last, key="se")
    st.caption("Each value is a separate trial and is counted in the experiment ledger – sensitivity analysis is "
               "for robustness checking, not for picking the best value in-sample.")
    if st.button("Run sensitivity"):
        try:
            values = [type(params[p][0])(float(x)) if isinstance(params[p][0], int) else float(x)
                      for x in vals.split(",") if x.strip()]
        except ValueError:
            st.error("Could not parse values.")
            values = []
        if values:
            with st.spinner(f"Running {len(values)} backtests…"):
                base_cfg = cfg
                if p == "sue_weight":  # keep weights summing to one
                    out = []
                    for v in values:
                        r = BacktestEngine(db, cfg.replace(sue_weight=v, ear_weight=1 - v), None, cal).run(ss, se, persist=False)
                        out.append({"sue_weight": v, "cagr": r.metrics.get("cagr"), "sharpe": r.metrics.get("sharpe"),
                                    "max_drawdown": r.metrics.get("max_drawdown"), "n_trades": r.metrics.get("n_trades"),
                                    "avg_positions": r.metrics.get("avg_positions")})
                    df = pd.DataFrame(out)
                else:
                    df = sensitivity(db, base_cfg, p, values, ss, se, cal)
            st.session_state["sens"] = (p, df)
            for rec in df.to_dict("records"):
                record_experiment(db, None, "sensitivity", p, {**cfg.to_dict(), p: rec[p]},
                                  {k: rec[k] for k in ("cagr", "sharpe")}, None, "recorded", ss, se)
    if "sens" in st.session_state:
        p_, df = st.session_state["sens"]
        st.plotly_chart(charts.bar_chart(df[p_].astype(str), df["sharpe"], f"Net Sharpe by {p_}", 260, ".2f"),
                        width="stretch")
        st.dataframe(df, hide_index=True, width="stretch")

with tabs[6]:
    st.caption("Chronological walk-forward: for each test year, parameters are chosen ONLY from backtests on the "
               "preceding training window, separated by a purge + embargo of holding_days + 5 sessions. The test year "
               "is then run once with the chosen parameters. Every training run counts as a trial. Runtime grows with "
               "grid size × years (≈4 minutes for the default grid on demo data).")
    c1, c2, c3 = st.columns(3)
    ty = c1.number_input("Training years", 1, 8, 3)
    pcts = c2.multiselect("Grid: entry percentile", [0.7, 0.8, 0.85, 0.9, 0.95], [0.8, 0.9])
    sws = c3.multiselect("Grid: SUE weight (EAR = 1 − SUE)", [0.0, 0.3, 0.5, 0.7, 1.0], [0.3, 0.5, 0.7])
    if st.button("Run walk-forward", type="primary"):
        grid = {"entry_percentile": pcts or [cfg.entry_percentile], "sue_weight": sws or [cfg.sue_weight]}
        bar = st.progress(0.0, "Walk-forward…")
        try:
            wf = walk_forward(db, cfg, train_years=int(ty), grid=grid, progress_cb=lambda f: bar.progress(min(f, 1.0)))
            st.session_state["wf"] = wf
            for tr in wf.trials:
                record_experiment(db, None, "walk_forward_trial", "PEAD composite", tr["params"],
                                  {"train_score": tr["score"], "fold": tr["fold"]}, None, "recorded")
            record_experiment(db, None, "walk_forward", "PEAD composite", {"grid": grid, "train_years": int(ty)},
                              {"oos_sharpe": wf.oos_metrics.get("sharpe"), "oos_cagr": wf.oos_metrics.get("cagr")},
                              {"dsr": wf.dsr, "folds": wf.folds.to_dict("records")}, "recorded")
        except Exception as e:
            st.error(f"Walk-forward failed: {e}")
    if "wf" in st.session_state:
        wf = st.session_state["wf"]
        m = wf.oos_metrics
        c = st.columns(5)
        c[0].metric("OOS CAGR", ui.pct(m.get("cagr")))
        c[1].metric("OOS Sharpe", ui.num(m.get("sharpe")))
        c[2].metric("OOS max DD", ui.pct(m.get("max_drawdown")))
        c[3].metric("Deflated Sharpe (prob.)", ui.num(wf.dsr.get("dsr"), 3))
        c[4].metric("Trials counted", wf.dsr.get("n_trials"))
        if wf.dsr.get("note"):
            st.caption("DSR note: " + wf.dsr["note"])
        st.plotly_chart(charts.equity_chart({"Out-of-sample (chained test years)": wf.oos_equity, "IWM": wf.oos_benchmark},
                                            "Walk-forward out-of-sample equity"), width="stretch")
        st.dataframe(wf.folds, hide_index=True, width="stretch")
        st.info("Result classes: walk-forward test years are **out-of-sample historical** results; they still carry "
                "survivorship bias on real data. Only paper-trading results from a forward start date are true "
                "forward tests.")

with tabs[7]:
    st.caption("Research thresholds – not guarantees of future performance. Inputs: the walk-forward OOS Sharpe, the "
               "cost-stress table, and the trades/buckets of the run selected on the Results tab.")
    wf = st.session_state.get("wf")
    stress = st.session_state.get("stress")
    tr = b = None
    if not runs.empty:
        rid = st.session_state.get("sel_run") or runs.iloc[0]["run_id"]
        rr = load_run(db, rid)
        tr = rr.get("trades")
        b = bucket_performance(tr) if tr is not None else None
        st.caption(f"Trade-based criteria use run **{rr.get('name')}**.")
    crit = acceptance_criteria(wf.oos_metrics.get("sharpe") if wf else None, stress, tr, b)
    for c in crit:
        icon = "✅" if c["passed"] else "❌"
        v = c["value"]
        vs_ = ui.num(v) if isinstance(v, float) else (str(v) if v is not None else "–")
        st.markdown(f"{icon} **{c['criterion']}** — value: `{vs_}` · {c['note']}")
    n_pass = sum(c["passed"] for c in crit)
    st.markdown(f"**{n_pass} / {len(crit)} criteria met.**")
