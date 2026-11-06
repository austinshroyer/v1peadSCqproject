from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from app.components import charts, state, ui
from backtesting.metrics import equity_metrics

ui.header("Overview", "Paper portfolio, benchmark, system health and recent activity")
acct_id = state.settings().paper_account_id
acct = state.q_live("SELECT * FROM paper_accounts WHERE account_id = ?", (acct_id,))
eq = state.q_live("SELECT * FROM paper_equity WHERE account_id = ? ORDER BY date", (acct_id,))

source = "paper"
if acct.empty or len(eq) < 2:
    runs = state.q_live("SELECT run_id, name FROM backtest_runs WHERE kind = 'backtest' ORDER BY created_at DESC LIMIT 1")
    if not runs.empty:
        source = "backtest"
        eq = state.q_live("SELECT date, equity, cash, positions_value, n_positions, benchmark, drawdown, risk_status "
                          "FROM backtest_equity WHERE run_id = ? ORDER BY date", (runs.iloc[0]["run_id"],))
        st.caption(f"No active paper account yet – showing the latest backtest **{runs.iloc[0]['name']}**. "
                   "Create a paper account on the Paper Trading page.")

if eq.empty:
    ui.empty_state("No portfolio history yet.", "Run a backtest on **Strategy Research** or start a paper account on "
                   "**Paper Trading**.")
else:
    eq["date"] = pd.to_datetime(eq["date"])
    e = eq.set_index("date")
    m = equity_metrics(e["equity"]) if len(e) > 2 else {}
    last, prev = e.iloc[-1], (e.iloc[-2] if len(e) > 1 else e.iloc[-1])
    init = float(acct.iloc[0]["initial_capital"]) if source == "paper" and not acct.empty else float(e["equity"].iloc[0])
    dd = 1 - last["equity"] / e["equity"].cummax().iloc[-1]
    c = st.columns(5)
    c[0].metric("Equity", ui.money(last["equity"]), ui.pct(last["equity"] / prev["equity"] - 1, 2, True) + " today")
    c[1].metric("Daily P&L", ui.money(last["equity"] - prev["equity"]))
    c[2].metric("Total return", ui.pct(last["equity"] / init - 1, 2, True))
    c[3].metric("Current drawdown", ui.pct(-dd, 1))
    c[4].metric("Sharpe (since start)", ui.num(m.get("sharpe")))
    c = st.columns(5)
    c[0].metric("Open positions", int(last["n_positions"]))
    c[1].metric("Cash", ui.money(last["cash"]))
    c[2].metric("Exposure", ui.pct(last["positions_value"] / last["equity"] if last["equity"] else 0))
    b = e["benchmark"].dropna()
    bret = b.iloc[-1] / b.iloc[0] - 1 if len(b) > 1 else np.nan
    c[3].metric("IWM over period", ui.pct(bret, 2, True))
    c[4].metric("Excess vs IWM", ui.pct((last["equity"] / e["equity"].iloc[0] - 1) - bret, 2, True) if np.isfinite(bret) else "–")

    left, right = st.columns([2.2, 1])
    with left:
        series = {"Strategy" + (" (paper)" if source == "paper" else " (backtest)"): e["equity"]}
        if len(b) > 1:
            series["IWM"] = b
        st.plotly_chart(charts.equity_chart(series, height=330), width="stretch")
        st.plotly_chart(charts.drawdown_chart(e["equity"], height=200), width="stretch")
    with right:
        st.subheader("System health")
        status = acct.iloc[0]["status"] if not acct.empty else "–"
        risk = (acct.iloc[0]["risk_status"] if not acct.empty else last.get("risk_status")) or "NORMAL"
        st.markdown("Paper account: " + (ui.status_badge(status) if status != "–" else "not created"), unsafe_allow_html=True)
        st.markdown("Risk status: " + ui.status_badge(risk), unsafe_allow_html=True)
        checks = state.q_live("""SELECT check_name, status, n_issues FROM data_quality_checks
                                 WHERE checked_at = (SELECT MAX(checked_at) FROM data_quality_checks)""")
        if checks.empty:
            st.markdown(ui.status_badge("PAUSED", "Data checks not run"), unsafe_allow_html=True)
        else:
            fails = int((checks["status"] == "fail").sum())
            warns = int((checks["status"] == "warn").sum())
            st.markdown("Data integrity: " + (ui.status_badge("HALTED", f"{fails} failing") if fails else
                        ui.status_badge("REDUCED", f"{warns} warnings") if warns else ui.status_badge("NORMAL", "all checks pass")),
                        unsafe_allow_html=True)
        st.markdown(f"<div class='pead-kv'>last price update: {str(state.meta('last_price_update', '–'))[:19]}<br>"
                    f"last SEC update: {state.meta('last_sec_update', '–')}<br>"
                    f"last pipeline run: {str(state.meta('last_pipeline_run', '–'))[:19]}<br>"
                    f"paper processed through: {str(acct.iloc[0]['last_processed_date'])[:10] if not acct.empty else '–'}</div>",
                    unsafe_allow_html=True)
        runs = state.q_live("SELECT step, status, finished_at FROM pipeline_runs ORDER BY finished_at DESC LIMIT 8")
        if not runs.empty:
            st.dataframe(runs, hide_index=True, width="stretch", height=250)

st.subheader("Recent activity")
c1, c2 = st.columns(2)
with c1:
    st.caption("Latest simulated fills (paper)")
    f = state.q_live("SELECT fill_date, ticker, side, price, notional, cost FROM paper_trading_fills "
                     "WHERE account_id = ? ORDER BY created_at DESC, fill_date DESC LIMIT 12", (acct_id,))
    if f.empty:
        st.caption("No fills yet.")
    else:
        st.dataframe(f, hide_index=True, width="stretch",
                     column_config={"price": st.column_config.NumberColumn(format="$%.2f"),
                                    "notional": st.column_config.NumberColumn(format="$%,.0f"),
                                    "cost": st.column_config.NumberColumn(format="$%,.2f")})
with c2:
    st.caption("Risk events")
    r = state.q_live("SELECT as_of, scope, trigger, action, explanation FROM risk_events ORDER BY event_ts DESC LIMIT 12")
    if not r.empty:
        st.dataframe(r, hide_index=True, width="stretch")
    else:
        st.caption("No risk events.")
