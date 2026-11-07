"""PEAD Research Terminal – Streamlit entry point (`python run.py`)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

st.set_page_config(page_title="PEAD Research Terminal", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")

from app.components import state, ui  # noqa: E402
from core.logging_utils import configure_logging  # noqa: E402

configure_logging(state.settings().log_level, state.settings().log_dir)
ui.inject_css()

PAGES = ROOT / "app" / "pages"
nav = st.navigation({
    "Monitor": [
        st.Page(str(PAGES / "overview.py"), title="Overview", icon=":material/dashboard:", default=True),
        st.Page(str(PAGES / "market_earnings.py"), title="Market & Earnings", icon=":material/event_note:"),
        st.Page(str(PAGES / "portfolio.py"), title="Portfolio", icon=":material/pie_chart:"),
        st.Page(str(PAGES / "paper_trading_page.py"), title="Paper Trading", icon=":material/receipt_long:", url_path="paper_trading"),
        st.Page(str(PAGES / "risk_management.py"), title="Risk Management", icon=":material/shield:"),
    ],
    "Research": [
        st.Page(str(PAGES / "strategy_research.py"), title="Strategy Research", icon=":material/science:"),
        st.Page(str(PAGES / "ai_research_page.py"), title="AI Research Lab", icon=":material/psychology:", url_path="ai_research"),
        st.Page(str(PAGES / "stochastic_discovery_page.py"), title="Stochastic Discovery", icon=":material/biotech:",
                url_path="stochastic_discovery"),
    ],
    "System": [
        st.Page(str(PAGES / "settings.py"), title="Settings & Data", icon=":material/settings:"),
    ],
})

with st.sidebar:
    st.markdown('<div class="pead-side-title">PEAD RESEARCH TERMINAL</div>', unsafe_allow_html=True)
    st.caption("Small-cap post-earnings drift · research · backtest · paper trade")
    has_real = state.real_has_data()
    options = ["DEMO", "REAL"]
    cur = state.data_mode()
    choice = st.radio("Data source", options, index=options.index(cur), horizontal=True,
                      help="DEMO = synthetic data (separate database). REAL = SEC EDGAR + Yahoo data you collected.")
    if choice != cur:
        st.session_state.data_mode = choice
        st.rerun()
    if choice == "REAL" and not has_real:
        st.warning("No real data collected yet. Go to **Settings & Data** to configure the SEC User-Agent and run the "
                   "initial collection.")
    st.markdown(f"<span class='pead-note'>DB: <code>{state.db_path().name}</code></span>", unsafe_allow_html=True)
    acct = state.q_live("SELECT status, risk_status FROM paper_accounts WHERE account_id = ?",
                        (state.settings().paper_account_id,))
    if not acct.empty:
        st.markdown("Paper: " + ui.status_badge(acct.iloc[0]["status"]) + " " +
                    ui.status_badge(acct.iloc[0]["risk_status"] or "NORMAL"), unsafe_allow_html=True)
    st.caption("Simulated paper trading only – no broker connection.")

nav.run()
