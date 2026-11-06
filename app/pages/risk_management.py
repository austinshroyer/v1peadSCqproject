from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

from app.components import charts, state, ui
from backtesting.engine import load_run
from config.settings import StrategyConfig
from core.risk import STATUS_TEXT, sharpe_floor_from_backtest

ui.header("Risk Management", "Portfolio-level controls, limit utilisation and the kill-switch log")
acct_id = state.settings().paper_account_id
acct = state.q_live("SELECT * FROM paper_accounts WHERE account_id = ?", (acct_id,))
if acct.empty:
    ui.empty_state("No paper account – risk monitoring runs on the paper portfolio.",
                   "Backtest risk events are shown on Strategy Research → Results.")
    st.stop()
a = acct.iloc[0]
cfg = StrategyConfig.from_dict(json.loads(a["config_json"]))
scope = f"paper:{acct_id}"
rm = state.q_live("SELECT * FROM risk_metrics WHERE scope = ? ORDER BY as_of", (scope,))
ev = state.q_live("SELECT * FROM risk_events WHERE scope = ? ORDER BY event_ts DESC", (scope,))
eq = state.q_live("SELECT date, equity FROM paper_equity WHERE account_id = ? ORDER BY date", (acct_id,))

status = a["risk_status"] or "NORMAL"
acct_status = a["status"]
with st.container(border=True):
    c1, c2 = st.columns([1, 3])
    c1.markdown("### Kill-switch")
    c1.markdown(ui.status_badge(status), unsafe_allow_html=True)
    c1.markdown("Account: " + ui.status_badge(acct_status), unsafe_allow_html=True)
    expl = STATUS_TEXT.get(status, status)
    last_trig = ev[ev["action"] == status].head(1)
    if status != "NORMAL" and not last_trig.empty:
        expl += f"\n\n**Why:** {last_trig.iloc[0]['explanation']} (since {last_trig.iloc[0]['as_of']})"
    if acct_status == "HALTED":
        expl += f"\n\n**Account halted:** {a['halt_reason']}"
    c2.markdown(expl)
    c2.markdown("""
| Trigger | Threshold | Action |
|---|---|---|
| Drawdown | > {r:.0%} | new position sizes × {f:g} |
| Drawdown | > {s:.0%} | stop new entries; positions run off |
| 6-month Sharpe | < reference backtest 5th pct. | pause new entries; investigate |
| Reconciliation | any mismatch | halt paper trading |
""".format(r=cfg.dd_reduce_threshold, f=cfg.dd_reduce_factor, s=cfg.dd_stop_threshold))

if rm.empty:
    st.caption("No risk metrics yet – run the paper account.")
    st.stop()
r = rm.iloc[-1]
floor = None
if a.get("reference_run_id"):
    run = load_run(state.db_path(), a["reference_run_id"])
    if run:
        floor = sharpe_floor_from_backtest(run["equity"]["equity"])

st.subheader("Limit utilisation")
rows = [
    ("Drawdown vs reduce trigger", r["drawdown"], cfg.dd_reduce_threshold),
    ("Drawdown vs stop trigger", r["drawdown"], cfg.dd_stop_threshold),
    ("Largest position vs cap", r["max_position_weight"], cfg.max_position_weight),
    ("Largest sector vs cap", r["max_sector_weight"], cfg.max_sector_weight),
    ("Holdings vs max", r["n_positions"], cfg.max_holdings),
    ("Gross exposure vs 100%", r["gross_exposure"], 1.0),
]
util = pd.DataFrame([{"limit": n, "current": v, "limit_value": lim, "utilisation": (v / lim if lim else np.nan)}
                     for n, v, lim in rows])
st.dataframe(util, hide_index=True, width="stretch",
             column_config={"utilisation": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.0f%%"),
                            "current": st.column_config.NumberColumn(format="%.4f"),
                            "limit_value": st.column_config.NumberColumn(format="%.4f")})
st.caption("Position sizes can drift above the 4% entry cap with price moves; the cap is enforced at entry.")

c = st.columns(6)
c[0].metric("Drawdown", ui.pct(-r["drawdown"]))
c[1].metric("Vol (20d, ann.)", ui.pct(r["vol_20d"]))
c[2].metric("Vol (60d, ann.)", ui.pct(r["vol_60d"]))
c[3].metric("Sharpe 6m / floor", f"{ui.num(r['sharpe_6m'])} / {ui.num(floor) if floor is not None else 'n/a'}")
c[4].metric("Cash weight", ui.pct(r["cash_weight"]))
c[5].metric("Top sector", f"{r['max_sector']} {ui.pct(r['max_sector_weight'], 0)}")

eq["date"] = pd.to_datetime(eq["date"])
c1, c2 = st.columns(2)
if len(eq) > 1:
    c1.plotly_chart(charts.drawdown_chart(eq.set_index("date")["equity"], "Drawdown vs triggers", 280,
                                          (cfg.dd_reduce_threshold, cfg.dd_stop_threshold)), width="stretch")
rm["as_of"] = pd.to_datetime(rm["as_of"])
fig = charts.go.Figure()
fig.add_trace(charts.go.Scatter(x=rm["as_of"], y=rm["vol_60d"], name="Vol 60d", mode="lines",
                                line=dict(width=2, color=charts.S(0))))
fig.add_trace(charts.go.Scatter(x=rm["as_of"], y=rm["gross_exposure"], name="Gross exposure", mode="lines",
                                line=dict(width=2, color=charts.S(1))))
c2.plotly_chart(charts.base_layout(fig, "Volatility & exposure", 280, ".0%"), width="stretch")
sw = json.loads(r["details_json"] or "{}")
if sw:
    st.plotly_chart(charts.sector_bars(sw, cfg.max_sector_weight, "Current sector exposure (of equity)"), width="stretch")

st.subheader("Risk event history")
if ev.empty:
    st.caption("No risk events recorded.")
else:
    st.dataframe(ev[["event_ts", "as_of", "trigger", "action", "severity", "value", "threshold", "explanation"]],
                 hide_index=True, width="stretch", height=320)
