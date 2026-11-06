from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

from app.components import charts, state, ui
from backtesting.engine import list_runs
from backtesting.metrics import equity_metrics
from core.signals import load_calendar
from paper_trading.engine import PaperTradingEngine
from paper_trading.reconciliation import reconcile

ui.header("Paper Trading", "Internal simulator – every fill is SIMULATED; nothing is sent to a broker")
db = state.db_path()
acct_id = state.settings().paper_account_id
eng = PaperTradingEngine(db, acct_id)
acct = eng.account()
cfg = state.strategy_cfg()
cal = load_calendar(db, cfg.ear_benchmark)
last_d = cal.sessions[cal.n_historical - 1]

# ---- controls ---------------------------------------------------------------
with st.container(border=True):
    if acct is None:
        st.markdown("**Create paper account** – uses the current Strategy Research parameters.")
        c1, c2, c3 = st.columns([1, 1, 2])
        sd = c1.date_input("Start date", last_d.date(), max_value=last_d.date(),
                           help="Today = a true forward test. An earlier date replays history through the paper "
                                "engine (useful for exploring; labelled as a replay, not a forward test).")
        runs = list_runs(db, "backtest")
        ref = c2.selectbox("Reference backtest (for Sharpe kill-switch)", ["none"] + runs["run_id"].tolist() if not runs.empty else ["none"])
        c3.markdown(f"Capital **{ui.money(cfg.initial_capital)}** · mode **{cfg.signal_mode}** · "
                    f"top {1 - cfg.entry_percentile:.0%} · max {cfg.max_holdings} names")
        if st.button("Create account", type="primary"):
            eng.create_account(cfg, sd, None if ref == "none" else ref)
            st.rerun()
        st.stop()
    a = acct
    replay = pd.Timestamp(a["start_date"]) < pd.Timestamp(a["created_at"]).normalize() - pd.Timedelta(days=3)
    c = st.columns([1.2, 1.2, 1, 1, 1, 1.4])
    c[0].markdown("Account: " + ui.status_badge(a["status"]), unsafe_allow_html=True)
    c[1].markdown("Risk: " + ui.status_badge(a["risk_status"] or "NORMAL"), unsafe_allow_html=True)
    if c[2].button("▶ Run now", type="primary", disabled=a["status"] != "RUNNING"):
        bar = st.progress(0.0, "Processing new sessions…")
        try:
            res = eng.run(progress_cb=lambda f: bar.progress(min(f, 1.0)))
            st.session_state["paper_msg"] = res
        except Exception as e:
            st.session_state["paper_msg"] = {"error": str(e)}
        state.clear_caches()
        st.rerun()
    if a["status"] == "RUNNING":
        if c[3].button("❚❚ Pause"):
            eng.set_status("PAUSED", "user")
            st.rerun()
    else:
        if c[3].button("▶ Resume"):
            rec = reconcile(db, acct_id)
            if rec["ok"]:
                eng.set_status("RUNNING", "user resumed (reconciliation OK)")
            else:
                st.error("Cannot resume: reconciliation still failing – " + "; ".join(rec["issues"][:3]))
            st.rerun()
    with c[4].popover("↺ Reset"):
        st.warning("Deletes all paper orders, fills, positions and equity history for this account.")
        rd = st.date_input("New start date", last_d.date(), max_value=last_d.date(), key="reset_date")
        use_new = st.checkbox("Use current Strategy Research parameters", True)
        if st.button("Confirm reset", type="primary"):
            eng.reset(cfg if use_new else None, rd)
            state.clear_caches()
            st.rerun()
    c[5].markdown(f"<span class='pead-note'>start {str(a['start_date'])[:10]} · processed through "
                  f"{str(a['last_processed_date'])[:10]} · latest data {last_d.date()}</span>", unsafe_allow_html=True)
    if replay:
        st.warning("This account was started in the past: sessions before its creation date are a **historical "
                   "replay** through the paper engine, not a forward test. Only sessions after "
                   f"{str(a['created_at'])[:10]} are true forward-test results.", icon="⚠️")
    if "paper_msg" in st.session_state:
        st.info(f"Last run: {st.session_state.pop('paper_msg')}")
    if a.get("halt_reason") and a["status"] == "HALTED":
        st.error(f"HALTED: {a['halt_reason']}")

eq = state.q_live("SELECT * FROM paper_equity WHERE account_id = ? ORDER BY date", (acct_id,))
eq["date"] = pd.to_datetime(eq["date"])
e = eq.set_index("date")
cash = float(a["cash"])
lastrow = e.iloc[-1] if len(e) else None
c = st.columns(6)
equity = float(lastrow["equity"]) if lastrow is not None else float(a["initial_capital"])
prev = float(e["equity"].iloc[-2]) if len(e) > 1 else equity
c[0].metric("Account equity", ui.money(equity))
c[1].metric("Cash", ui.money(cash))
c[2].metric("Daily P&L", ui.money(equity - prev), ui.pct(equity / prev - 1 if prev else 0, 2, True))
c[3].metric("Cumulative return", ui.pct(equity / float(a["initial_capital"]) - 1, 2, True))
c[4].metric("Realized P&L", ui.money(a["realized_pnl"]))
c[5].metric("Costs paid", ui.money(a["cum_costs"]))

if len(e) > 1:
    b = e["benchmark"].dropna()
    series = {"Paper account": e["equity"]}
    if len(b) > 1:
        series["IWM"] = b
    c1, c2 = st.columns([2, 1])
    c1.plotly_chart(charts.equity_chart(series, "Paper equity vs IWM (indexed)"), width="stretch")
    dp = e["equity"].diff().dropna().tail(60)
    c2.plotly_chart(charts.bar_chart(dp.index.strftime("%m-%d"), dp.values, "Daily P&L (last 60 sessions)", 340, ",.0f"),
                    width="stretch")
    m = equity_metrics(e["equity"])
    st.caption(f"Sharpe {ui.num(m.get('sharpe'))} · max DD {ui.pct(m.get('max_drawdown'))} · "
               f"vol {ui.pct(m.get('ann_vol'))} over {len(e)} sessions")

tabs = st.tabs(["Open positions", "Pending orders", "Simulated fills", "Trade history", "Reconciliation"])
with tabs[0]:
    pos = state.q_live("SELECT * FROM portfolio_positions WHERE account_id = ?", (acct_id,))
    if pos.empty:
        st.caption("No open positions.")
    else:
        pos["value"] = pos["units"] * pos["last_adj_price"]
        pos["unrealized_pnl"] = pos["value"] - pos["entry_notional"] - pos["entry_cost"]
        st.dataframe(pos[["ticker", "sector", "entry_date", "entry_price", "last_price", "shares", "value",
                          "unrealized_pnl", "planned_exit_date"]], hide_index=True, width="stretch",
                     column_config={"value": st.column_config.NumberColumn(format="$%,.0f"),
                                    "unrealized_pnl": st.column_config.NumberColumn(format="$%,.0f"),
                                    "entry_price": st.column_config.NumberColumn(format="$%.2f"),
                                    "last_price": st.column_config.NumberColumn(format="$%.2f")})
with tabs[1]:
    o = state.q_live("SELECT execution_date, ticker, side, order_type, notional, units, reason, decision_date, order_id "
                     "FROM paper_trading_orders WHERE account_id = ? AND status = 'PENDING' ORDER BY execution_date",
                     (acct_id,))
    if not o.empty:
        st.dataframe(o, hide_index=True, width="stretch")
    else:
        st.caption("No pending orders.")
    allo = state.q_live("SELECT status, side, COUNT(*) n FROM paper_trading_orders WHERE account_id = ? GROUP BY 1, 2",
                        (acct_id,))
    if not allo.empty:
        st.caption("Order status counts (EXPIRED/UNFILLED = security did not trade on the execution session)")
        st.dataframe(allo, hide_index=True)
with tabs[2]:
    f = state.q_live("SELECT fill_date, ticker, side, price, units, shares, notional, cost, cost_bps, spread_bps, "
                     "impact_bps, spread_source, simulated, order_id FROM paper_trading_fills WHERE account_id = ? "
                     "ORDER BY fill_date DESC", (acct_id,))
    st.caption("simulated = TRUE on every row: fills are modelled (open/close price ± cost model), not broker executions.")
    if not f.empty:
        st.dataframe(f, hide_index=True, width="stretch", height=380)
    else:
        st.caption("No fills yet.")
with tabs[3]:
    t = state.q_live("SELECT * FROM paper_closed_trades WHERE account_id = ? ORDER BY exit_date DESC", (acct_id,))
    if t.empty:
        st.caption("No closed trades yet.")
    else:
        c = st.columns(3)
        c[0].metric("Closed trades", len(t))
        c[1].metric("Hit rate", ui.pct((t["net_pnl"] > 0).mean()))
        c[2].metric("Avg net return", ui.pct(t["net_return"].mean(), 2))
        st.dataframe(t.drop(columns=["account_id"]), hide_index=True, width="stretch", height=360)
with tabs[4]:
    rec = reconcile(db, acct_id)
    st.markdown(("✅ **Reconciled** – " if rec["ok"] else "❌ **Mismatch** – ") +
                f"cash {ui.money(rec.get('cash'), 2)} vs ledger {ui.money(rec.get('cash_ledger'), 2)}; "
                f"{rec.get('n_positions')} positions vs {rec.get('n_ledger_positions')} in ledger.")
    for i in rec["issues"]:
        st.error(i)
    st.caption("Cash and units are re-derived from the immutable fill ledger before every run; any mismatch halts the "
               "account until resolved.")
