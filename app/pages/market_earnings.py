from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from app.components import charts, state, ui
from core.signals import load_calendar

ui.header("Market & Earnings", "Earnings events, SUE / EAR signals, composite rankings and the investable universe")
cfg = state.strategy_cfg()
try:
    sig = state.signals(cfg)
except Exception as e:
    ui.empty_state(f"Signals unavailable: {e}", "Collect data (Settings & Data) or switch to DEMO.")
    st.stop()
if sig.empty:
    ui.empty_state("No earnings events in the database yet.")
    st.stop()

st.caption(f"Signal mode **{cfg.signal_mode}** · weights SUE {cfg.sue_weight:g} / EAR {cfg.ear_weight:g} · "
           f"entry ≥ {cfg.entry_percentile:.0%} rank in trailing {cfg.standardization_window_days}-day window · "
           "change parameters on Strategy Research.")
sig = sig.copy()
for c in ("available_time_utc", "day0", "observable_date", "entry_date", "projected_next_earnings"):
    sig[c] = pd.to_datetime(sig[c])
last_day = sig["observable_date"].max()

tabs = st.tabs(["Recent & new qualifying", "Upcoming (projected)", "Rankings", "Universe", "Event inspector",
                "Distributions"])

# ---- filters -------------------------------------------------------------
with st.sidebar:
    st.markdown("**Filters**")
    tick = st.text_input("Ticker contains").strip().upper()
    sectors = sorted(sig["sector"].dropna().unique())
    sec = st.multiselect("Sector", sectors)
    mc = st.slider("Market cap ($M)", 0, 5000, (0, 5000), 25)
    days = st.slider("Lookback (days)", 7, 730, 90, 7)

f = sig[sig["available_time_utc"] >= last_day - pd.Timedelta(days=days)]
if tick:
    f = f[f["ticker"].str.contains(tick, na=False)]
if sec:
    f = f[f["sector"].isin(sec)]
f = f[(f["market_cap"].fillna(0) >= mc[0] * 1e6) & ((f["market_cap"].fillna(0) <= mc[1] * 1e6) | (mc[1] == 5000))]

cols = ["ticker", "company_name", "sector", "available_time_utc", "timing", "classification", "eps", "expected_eps",
        "sue_raw", "sue", "ear", "z_sue", "z_ear", "composite", "rank_pct", "market_cap", "price", "adv20",
        "in_universe", "selected", "entry_date", "exclusion", "sue_flag", "data_flags"]
colcfg = {
    "available_time_utc": st.column_config.DatetimeColumn("available (UTC)", format="YYYY-MM-DD HH:mm"),
    "entry_date": st.column_config.DateColumn("entry"),
    "market_cap": st.column_config.NumberColumn("mcap", format="$%,.0f"),
    "adv20": st.column_config.NumberColumn("ADV20", format="$%,.0f"),
    "price": st.column_config.NumberColumn(format="$%.2f"),
    "rank_pct": st.column_config.ProgressColumn("rank", min_value=0, max_value=1, format="%.2f"),
    "eps": st.column_config.NumberColumn(format="%.3f"), "expected_eps": st.column_config.NumberColumn(format="%.3f"),
    "sue_raw": st.column_config.NumberColumn("SUE raw", format="%.2f"),
    "sue": st.column_config.NumberColumn("SUE (wins.)", format="%.2f"),
    "ear": st.column_config.NumberColumn("EAR", format="%.3f"),
    "z_sue": st.column_config.NumberColumn(format="%.2f"), "z_ear": st.column_config.NumberColumn(format="%.2f"),
    "composite": st.column_config.NumberColumn(format="%.2f"),
}

with tabs[0]:
    c = st.columns(4)
    c[0].metric("Events in window", len(f))
    c[1].metric("Qualifying (universe + signal)", int(f["qualifies"].sum()))
    c[2].metric("Selected (top bucket)", int(f["selected"].sum()))
    c[3].metric("Latest observable date", str(last_day.date()))
    only_new = st.toggle("Only new qualifying announcements", value=False)
    view = f[f["selected"]] if only_new else f
    st.dataframe(view.sort_values("available_time_utc", ascending=False)[cols], hide_index=True, width="stretch",
                 column_config=colcfg, height=460)
    st.caption("SUE raw = un-winsorised audit value; SUE (wins.) clipped at the trailing window's 1st/99th percentiles. "
               "EAR = Σ(r − r_IWM) over days −1..+1 around day0; observable at the close of day0+1.")

with tabs[1]:
    st.caption("Projected from each company's own announcement one year earlier (+364 days). No external earnings "
               "calendar is used, so dates are estimates.")
    latest = sig.sort_values("available_time_utc").groupby("ticker").tail(1)
    up = latest[latest["projected_next_earnings"] >= last_day].sort_values("projected_next_earnings")
    if tick:
        up = up[up["ticker"].str.contains(tick, na=False)]
    if sec:
        up = up[up["sector"].isin(sec)]
    st.dataframe(up[["ticker", "company_name", "sector", "projected_next_earnings", "market_cap", "available_time_utc"]]
                 .rename(columns={"available_time_utc": "last announcement"}).head(300),
                 hide_index=True, width="stretch", column_config=colcfg)

with tabs[2]:
    win = sig[(sig["observable_date"] > last_day - pd.Timedelta(days=cfg.standardization_window_days)) & sig["qualifies"]]
    st.caption(f"All qualifying announcements in the current {cfg.standardization_window_days}-day standardisation "
               "window, ranked by composite score.")
    st.dataframe(win.sort_values("composite", ascending=False)[cols], hide_index=True, width="stretch",
                 column_config=colcfg, height=520)

with tabs[3]:
    snap = state.q("SELECT * FROM universe_snapshots WHERE snapshot_date = (SELECT MAX(snapshot_date) FROM universe_snapshots)")
    if snap.empty:
        st.caption("No universe snapshot yet – the daily pipeline stores one per run. Showing universe status at each "
                   "company's latest announcement instead.")
        latest = sig.sort_values("available_time_utc").groupby("ticker").tail(1)
        st.dataframe(latest[["ticker", "sector", "market_cap", "price", "adv20", "mcap_source", "in_universe", "exclusion"]],
                     hide_index=True, width="stretch", column_config=colcfg)
    else:
        c = st.columns(3)
        c[0].metric("Snapshot date", str(pd.Timestamp(snap["snapshot_date"].iloc[0]).date()))
        c[1].metric("Companies tracked", len(snap))
        c[2].metric("In investable universe", int(snap["in_universe"].sum()))
        st.dataframe(snap[["ticker", "sector", "market_cap", "price", "adv20", "passes_mcap", "passes_price", "passes_adv",
                           "passes_type", "in_universe", "exclusion"]].sort_values("market_cap", ascending=False),
                     hide_index=True, width="stretch", column_config=colcfg, height=480)
    st.caption("Security-type flags (ADR / SPAC / fund) come from current SEC metadata and are not point-in-time.")

with tabs[4]:
    opts = f.sort_values("available_time_utc", ascending=False)
    if opts.empty:
        st.caption("No events match the filters.")
    else:
        label = opts["ticker"] + " · " + opts["fiscal_period_end"].astype(str) + " · " + opts["event_id"]
        pick = st.selectbox("Event", label.tolist())
        r = opts.iloc[label.tolist().index(pick)]
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Point-in-time timeline**")
            st.markdown(f"""<div class='pead-kv'>
fiscal period end ...... {r['fiscal_period_end']}<br>
announced (local) ...... {r.get('announcement_local', '')}<br>
available (UTC) ........ {r['available_time_utc']}<br>
timing ................. {r['timing']} · {r['classification']}<br>
day0 ................... {r['day0'].date() if pd.notna(r['day0']) else '–'}<br>
observable after close . {r['observable_date'].date() if pd.notna(r['observable_date']) else '–'}<br>
earliest entry (open) .. {r['entry_date'].date() if pd.notna(r['entry_date']) else '–'}<br>
projected next earnings  {r['projected_next_earnings'].date() if pd.notna(r['projected_next_earnings']) else '–'}<br>
periodic report ........ {r['report_form']} {r['report_accession']} @ {r['report_available_utc']}<br>
EPS source lag (days) .. {ui.num(r['eps_source_lag_days'], 2)}<br>
flags .................. {r['data_flags'] or '–'} {('· ' + r['sue_flag']) if isinstance(r['sue_flag'], str) else ''}
</div>""", unsafe_allow_html=True)
            if isinstance(r.get("source_url"), str):
                st.markdown(f"[SEC source document]({r['source_url']})")
        with c2:
            st.markdown("**Signal calculation**")
            st.markdown(f"""<div class='pead-kv'>
EPS_q .................. {ui.num(r['eps'], 3)} ({r['eps_tag']})<br>
EPS_q−4 ................ {ui.num(r['eps_yago'], 3)}<br>
E[EPS_q] = EPS_q−4 + Δ̄  {ui.num(r['expected_eps'], 3)}<br>
σ(ΔEPS, last 8) ........ {ui.num(r['sue_sigma'], 4)} (n={int(r['sue_n']) if pd.notna(r['sue_n']) else 0})<br>
SUE raw / winsorised ... {ui.num(r['sue_raw'])} / {ui.num(r['sue'])}<br>
EAR (−1..+1 vs IWM) .... {ui.pct(r['ear'], 2)}<br>
z(SUE), z(EAR) ......... {ui.num(r['z_sue'])}, {ui.num(r['z_ear'])}<br>
composite / rank ....... {ui.num(r['composite'])} / {ui.pct(r['rank_pct'], 0)} (window n={int(r['window_n'] or 0)})<br>
market cap ............. {ui.big_money(r['market_cap'])} ({r['mcap_source']})<br>
price / ADV20 / σ60 .... {ui.money(r['price'], 2)} / {ui.big_money(r['adv20'])} / {ui.pct(r['vol60'], 2)}<br>
in universe / selected . {bool(r['in_universe'])} / {bool(r['selected'])} {('· excluded: ' + r['exclusion']) if isinstance(r['exclusion'], str) else ''}
</div>""", unsafe_allow_html=True)
        hist = state.q("SELECT period_end, value, form, filed_date, accession, derived FROM quarterly_financials "
                       "WHERE cik = ? AND metric = ? ORDER BY period_end, filed_date", (int(r["cik"]), r["eps_tag"]))
        if not hist.empty:
            st.markdown("**EPS history – every reported version (point-in-time audit trail)**")
            st.dataframe(hist, hide_index=True, width="stretch", height=240)

with tabs[5]:
    q = f[f["qualifies"]]
    c1, c2, c3 = st.columns(3)
    c1.plotly_chart(charts.histogram(q["sue"], "SUE (winsorised)", 250), width="stretch")
    c2.plotly_chart(charts.histogram(q["ear"], "EAR", 250, xfmt=".0%"), width="stretch")
    c3.plotly_chart(charts.histogram(q["composite"], "Composite", 250), width="stretch")
    st.plotly_chart(charts.scatter(q.dropna(subset=["sue", "ear"]).head(3000), "sue", "ear", None,
                                   "SUE vs EAR (qualifying events in window)", 340, hover=["ticker"]), width="stretch")
