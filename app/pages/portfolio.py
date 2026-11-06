from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

from app.components import charts, state, ui
from core.market import MarketPanel
from core.portfolio import size_entries
from core.signals import load_calendar

ui.header("Portfolio", "Current paper positions vs the model target portfolio")
db = state.db_path()
acct_id = state.settings().paper_account_id
acct = state.q_live("SELECT * FROM paper_accounts WHERE account_id = ?", (acct_id,))
cfg = state.strategy_cfg()
pos = state.q_live("SELECT * FROM portfolio_positions WHERE account_id = ?", (acct_id,))
pend = state.q_live("SELECT * FROM paper_trading_orders WHERE account_id = ? AND status = 'PENDING'", (acct_id,))

tabs = st.tabs(["Current positions", "Model target portfolio", "Position inspector"])
with tabs[0]:
    if acct.empty:
        ui.empty_state("No paper account.", "Create one on the Paper Trading page.")
    else:
        a = acct.iloc[0]
        cfg = cfg.__class__.from_dict(json.loads(a["config_json"]))
        cash = float(a["cash"])
        pv = float((pos["units"] * pos["last_adj_price"]).sum()) if not pos.empty else 0.0
        eq = cash + pv
        c = st.columns(5)
        c[0].metric("Equity", ui.money(eq))
        c[1].metric("Positions value", ui.money(pv))
        c[2].metric(f"Cash ({ui.pct(cash / eq if eq else 1)} of equity)", ui.money(cash))
        c[3].metric("Open positions", len(pos))
        c[4].metric("Pending orders", len(pend))
        if pos.empty:
            st.caption("No open positions.")
        else:
            cal = load_calendar(db, cfg.ear_benchmark)
            last_d = cal.sessions[cal.n_historical - 1]
            p = pos.copy()
            p["value"] = p["units"] * p["last_adj_price"]
            p["actual_weight"] = p["value"] / eq
            p["unrealized_pnl"] = p["value"] - p["entry_notional"] - p["entry_cost"]
            p["unrealized_ret"] = p["value"] / p["entry_notional"] - 1
            p["holding_sessions"] = [cal.sessions_between(d, last_d) for d in p["entry_date"]]
            p["sessions_to_exit"] = [cal.sessions_between(last_d, d) for d in p["planned_exit_date"]]
            sig = p["signal_json"].apply(lambda s: json.loads(s or "{}"))
            p["composite"] = sig.apply(lambda d: d.get("composite"))
            p["exit_rule"] = sig.apply(lambda d: d.get("exit_reason_planned"))
            show = ["ticker", "sector", "entry_date", "entry_price", "last_price", "shares", "value", "target_weight",
                    "actual_weight", "unrealized_pnl", "unrealized_ret", "holding_sessions", "planned_exit_date",
                    "sessions_to_exit", "exit_rule", "composite", "market_cap"]
            st.dataframe(p[show].sort_values("value", ascending=False), hide_index=True, width="stretch",
                         column_config={
                             "entry_price": st.column_config.NumberColumn(format="$%.2f"),
                             "last_price": st.column_config.NumberColumn(format="$%.2f"),
                             "shares": st.column_config.NumberColumn(format="%.0f"),
                             "value": st.column_config.NumberColumn(format="$%,.0f"),
                             "target_weight": st.column_config.NumberColumn(format="%.2f%%"),
                             "actual_weight": st.column_config.ProgressColumn(min_value=0, max_value=cfg.max_position_weight * 1.5, format="%.3f"),
                             "unrealized_pnl": st.column_config.NumberColumn(format="$%,.0f"),
                             "unrealized_ret": st.column_config.NumberColumn(format="%.3f"),
                             "market_cap": st.column_config.NumberColumn(format="$%,.0f")})
            st.caption("Target weight = weight assigned by the inverse-volatility sizing rule at entry; actual weight "
                       "drifts with prices (positions are not rebalanced until exit). Prices are total-return marked.")
            sw = p.groupby("sector")["value"].sum() / eq
            st.plotly_chart(charts.sector_bars(sw.to_dict(), cfg.max_sector_weight), width="stretch")
        if not pend.empty:
            st.markdown("**Pending orders (execute at next session)**")
            st.dataframe(pend[["execution_date", "ticker", "side", "order_type", "notional", "reason"]],
                         hide_index=True, width="stretch")

with tabs[1]:
    st.caption("What the strategy would hold *today* if started fresh: every selected signal whose entry session has "
               "passed and whose planned exit is still ahead, sized with the same inverse-volatility rule and "
               "constraints as the backtester (using today's equity = initial capital).")
    try:
        sig = state.signals(cfg)
        cal = load_calendar(db, cfg.ear_benchmark)
    except Exception as e:
        sig = pd.DataFrame()
        st.caption(f"Signals unavailable: {e}")
    if not sig.empty:
        last_d = cal.sessions[cal.n_historical - 1]
        s = sig[sig["selected"]].copy()
        s["entry_date"] = pd.to_datetime(s["entry_date"])
        s = s[(s["entry_date"] <= cal.next_session(last_d)) &
              (s["entry_date"] > cal.offset(last_d, -cfg.holding_days))]
        s = s.sort_values("available_time_utc").drop_duplicates("ticker", keep="last")
        if s.empty:
            st.caption("No live signals in the current holding window.")
        else:
            mk = MarketPanel.load(db, s["ticker"].tolist(), last_d - pd.Timedelta(days=10), last_d, cfg.ear_benchmark)
            s["vol60"] = [mk.last_valid("vol60", t, last_d) for t in s["ticker"]]
            s["adv20"] = [mk.last_valid("adv20", t, last_d) for t in s["ticker"]]
            sized = size_entries(s, cfg.initial_capital, cfg.initial_capital, {}, 0, cfg)
            tw = pd.DataFrame([{"ticker": z.ticker, "target_weight": z.target_weight, "raw_inv_vol_weight": z.raw_weight,
                                "notional": z.notional, "binding": ", ".join(z.binding)} for z in sized])
            if tw.empty:
                st.caption("No position passes the sizing constraints.")
            else:
                tw = tw.merge(s[["ticker", "sector", "composite", "rank_pct", "entry_date", "vol60", "market_cap"]], on="ticker")
                if not pos.empty:
                    tw = tw.merge(pos[["ticker", "units", "last_adj_price"]], on="ticker", how="left")
                    tw["held"] = tw["units"].notna()
                    tw = tw.drop(columns=["units", "last_adj_price"])
                c = st.columns(3)
                c[0].metric("Target names", len(tw))
                c[1].metric("Target invested", ui.pct(tw["target_weight"].sum()))
                c[2].metric("Target cash", ui.pct(1 - tw["target_weight"].sum()))
                if len(tw) < cfg.min_holdings_hint:
                    st.info(f"Only {len(tw)} names qualify (< ~{cfg.min_holdings_hint}); the model holds the remainder in cash.")
                st.dataframe(tw.sort_values("target_weight", ascending=False), hide_index=True, width="stretch",
                             column_config={"target_weight": st.column_config.NumberColumn(format="%.4f"),
                                            "notional": st.column_config.NumberColumn(format="$%,.0f"),
                                            "market_cap": st.column_config.NumberColumn(format="$%,.0f")})
                st.plotly_chart(charts.sector_bars((tw.groupby("sector")["target_weight"].sum()).to_dict(),
                                                   cfg.max_sector_weight, "Target sector exposure"), width="stretch")

with tabs[2]:
    if pos.empty:
        st.caption("No open positions to inspect.")
    else:
        t = st.selectbox("Position", pos["ticker"].tolist())
        r = pos[pos["ticker"] == t].iloc[0]
        sigd = json.loads(r["signal_json"] or "{}")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Original signal at entry**")
            st.json({k: v for k, v in sigd.items() if not k.startswith("_")})
        with c2:
            ev = state.q("SELECT * FROM earnings_events WHERE event_id = ?", (r["event_id"],))
            st.markdown("**Source earnings event**")
            if not ev.empty:
                st.json({k: str(v) for k, v in ev.iloc[0].to_dict().items()})
        px = state.q("SELECT date, adj_close FROM price_features WHERE ticker = ? AND date >= ? ORDER BY date",
                     (t, pd.Timestamp(r["entry_date"]) - pd.Timedelta(days=60)))
        if not px.empty:
            px["date"] = pd.to_datetime(px["date"])
            fig = charts.equity_chart({t: px.set_index("date")["adj_close"]}, f"{t} total-return price", 280, index=False)
            fig.add_vline(x=pd.Timestamp(r["entry_date"]), line=dict(dash="dot", width=1))
            fig.add_vline(x=pd.Timestamp(r["planned_exit_date"]), line=dict(dash="dot", width=1))
            st.plotly_chart(fig, width="stretch")
