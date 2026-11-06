from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from app.components import state, ui
from config.settings import PROJECT_ROOT, load_settings, update_env_file
from core.data_validation import run_all_checks
from core.database import table_counts

ui.header("Settings & Data", "Credentials, data sources, schedule, integrity checks and refresh controls")
s = state.settings()
db = state.db_path()

tabs = st.tabs(["Credentials", "Data sources", "Refresh controls", "Schedule", "Integrity checks", "Database",
                "Logs", "Known limitations"])

with tabs[0]:
    st.markdown("Secrets are written only to the local, git-ignored `.env` file.")
    with st.form("creds"):
        ua = st.text_input("SEC User-Agent (required for EDGAR)", s.sec_user_agent,
                           placeholder="Your Name your.email@domain.com",
                           help="SEC fair-access policy requires a descriptive User-Agent with contact email.")
        key = st.text_input("Anthropic API key (optional – LLM research assistant)", type="password",
                            placeholder="set" if s.anthropic_api_key_set else "not set")
        model = st.text_input("LLM model", s.llm_model)
        if st.form_submit_button("Save credentials", type="primary"):
            if ua:
                update_env_file("SEC_USER_AGENT", ua)
            if key:
                update_env_file("ANTHROPIC_API_KEY", key)
            if model:
                update_env_file("PEAD_LLM_MODEL", model)
            st.session_state.settings = load_settings()
            st.success("Saved to .env")
    st.markdown(("✅ SEC User-Agent looks valid" if s.sec_user_agent_valid() else "❌ SEC User-Agent missing or placeholder"))
    st.markdown(("✅ Anthropic key present" if os.getenv("ANTHROPIC_API_KEY") else "◻︎ Anthropic key not set (LLM features disabled)"))
    st.caption("Broker credentials (Alpaca / IBKR) are reserved in .env.example for a future integration; the MVP never "
               "connects to a broker.")

with tabs[1]:
    with st.form("datasrc"):
        c1, c2, c3 = st.columns(3)
        bench = c1.text_input("Benchmark", s.benchmark)
        extra = c2.text_input("Extra benchmarks (comma)", ",".join(s.extra_benchmarks))
        hstart = c3.text_input("Price history start", s.price_history_start)
        c1, c2, c3 = st.columns(3)
        maxc = c1.number_input("Max companies in candidate universe", 20, 5000, int(s.max_companies), 50,
                               help="Initial run downloads SEC + prices for this many small caps (~2 SEC requests each).")
        buf = c2.number_input("Market-cap screen buffer", 0.0, 2.0, float(s.candidate_mcap_buffer), 0.1)
        rps = c3.number_input("SEC requests / second (≤ 10)", 1.0, 10.0, float(s.sec_requests_per_second), 1.0)
        seeds = st.text_input("Always-include tickers (comma)", ",".join(s.seed_tickers))
        c1, c2, c3 = st.columns(3)
        cap = c1.number_input("Default initial capital", 10_000.0, 1e9, float(s.initial_capital), 100_000.0)
        spread = c2.number_input("Default assumed spread (bps)", 0.0, 1000.0, float(s.default_spread_bps), 5.0)
        k = c3.number_input("Default impact k", 0.0, 5.0, float(s.impact_k), 0.1)
        ftext = st.checkbox("Download 8-K Exhibit 99.1 press-release text (for text features)", s.fetch_press_release_text)
        if st.form_submit_button("Save", type="primary"):
            s.benchmark, s.price_history_start = bench.strip().upper(), hstart
            s.extra_benchmarks = [x.strip().upper() for x in extra.split(",") if x.strip()]
            s.max_companies, s.candidate_mcap_buffer, s.sec_requests_per_second = int(maxc), float(buf), float(rps)
            s.seed_tickers = [x.strip().upper() for x in seeds.split(",") if x.strip()]
            s.initial_capital, s.default_spread_bps, s.impact_k = cap, spread, k
            s.fetch_press_release_text = ftext
            s.save()
            for kk in list(st.session_state.keys()):
                if kk.startswith("cfg_"):
                    del st.session_state[kk]
            st.success("Saved to config/app_settings.json")
    st.markdown(f"Real database: `{s.db_path}`  \nDemo database: `{s.demo_db_path}`  \nRaw downloads: `{s.raw_dir}`")

with tabs[2]:
    st.markdown("**Current data source:** " + state.data_mode())
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Real data")
        st.caption("Initial collection: screen SEC filers → download submissions + company facts for candidates → "
                   "download prices since the history start → build features, events and signals. With 400 companies "
                   "expect ~10–20 minutes. Safe to re-run.")
        if st.button("Run initial collection", type="primary", disabled=not s.sec_user_agent_valid()):
            from pipeline.daily import initial_collect

            bar = st.progress(0.0)
            msg = st.empty()

            def prog(m, f):
                bar.progress(min(max(f, 0.0), 1.0))
                msg.caption(m)
            try:
                r = initial_collect(s, prog)
                st.session_state.data_mode = "REAL"
                state.clear_caches()
                st.success(f"Done: {r['steps']}")
            except Exception as e:
                st.error(f"Collection failed: {e}")
        steps = st.multiselect("Daily pipeline steps", ["sec", "prices", "features", "events", "validate", "signals",
                                                        "universe", "paper"], [])
        if st.button("Run daily pipeline (real)", disabled=not s.sec_user_agent_valid()):
            from pipeline.daily import run_daily

            bar = st.progress(0.0)
            try:
                r = run_daily(s, lambda m, f: bar.progress(min(f, 1.0), m), steps=steps or None)
                state.clear_caches()
                st.json(r)
            except Exception as e:
                st.error(str(e))
        if s.fetch_press_release_text and st.button("Fetch press releases (latest 200 events)",
                                                    disabled=not s.sec_user_agent_valid()):
            from ai_research.text_features import fetch_press_releases
            from collectors.http import SECClient

            with st.spinner("Downloading Exhibit 99.1 documents…"):
                n = fetch_press_releases(s.db_path, SECClient(s.sec_user_agent, s.raw_dir, s.sec_requests_per_second))
            st.success(f"{n} press releases scored")
        if not s.sec_user_agent_valid():
            st.warning("Configure the SEC User-Agent on the Credentials tab first.")
    with c2:
        st.markdown("#### Demo data")
        st.caption("Rebuilds the synthetic database (separate file). Paper account and backtests in DEMO are reset.")
        n = st.number_input("Synthetic companies", 50, 800, 250, 50)
        if st.button("Rebuild demo database"):
            from demo.synthetic import DemoSpec, build_demo_database

            with st.spinner("Generating and ingesting synthetic data…"):
                stats = build_demo_database(s.demo_db_path, DemoSpec(n_companies=int(n)))
            st.session_state.pop("db_init", None)
            state.clear_caches()
            st.success(stats)
        if st.button("Run daily pipeline (demo: validate, signals, universe, paper)"):
            from pipeline.daily import run_daily

            r = run_daily(s, demo=True)
            state.clear_caches()
            st.json(r)
    if st.button("Clear UI caches"):
        state.clear_caches()
        st.success("Caches cleared")

with tabs[3]:
    st.markdown(f"""
The daily job is idempotent and lock-protected, so it is safe if the scheduler fires twice or after a missed day
(the paper engine catches up every unprocessed session; collectors upsert).

**macOS launchd (recommended – runs missed jobs after sleep):**
```bash
scripts/install_schedule.sh
```
**cron alternative:**
```bash
scripts/install_schedule.sh --cron
```
Default time: Mon–Fri {s.schedule_time_local} local (override with `PEAD_HOUR` / `PEAD_MINUTE`).
Manual run: `python run.py daily`. Logs: `logs/daily_pipeline.log`, `logs/pead.jsonl`, and the `system_logs` table.

GitHub Actions (`.github/workflows/tests.yml`) runs the test suite on push; the data pipeline runs locally because
the database lives on your machine.
""")

with tabs[4]:
    if st.button("Run integrity checks", type="primary"):
        res = run_all_checks(db)
        st.session_state["checks"] = pd.DataFrame([{**r.__dict__, "status": r.status} for r in res])
    chk = st.session_state.get("checks")
    if chk is None:
        chk = state.q_live("SELECT check_name AS name, severity, status, n_issues, detail FROM data_quality_checks "
                           "WHERE checked_at = (SELECT MAX(checked_at) FROM data_quality_checks)")
    if chk is not None and not chk.empty:
        st.dataframe(chk, hide_index=True, width="stretch")
    st.caption("Look-ahead checks: announcement before period end, announcement after its source report, entry session "
               "opening before the information was public, signal observable before availability. The automated test "
               "suite (`python run.py test`) contains further look-ahead tests on synthetic data.")

with tabs[5]:
    counts = table_counts(db)
    st.dataframe(pd.DataFrame({"table": list(counts), "rows": list(counts.values())}), hide_index=True, width="stretch",
                 height=520)
    st.caption(f"Schema version: {state.q_live('SELECT MAX(version) v FROM schema_version')['v'].iloc[0]}")

with tabs[6]:
    pr = state.q_live("SELECT * FROM pipeline_runs ORDER BY started_at DESC LIMIT 100")
    st.markdown("**Pipeline runs**")
    st.dataframe(pr, hide_index=True, width="stretch", height=260)
    lv = st.selectbox("Level", ["WARNING", "ERROR", "INFO"])
    lg = state.q_live("SELECT * FROM system_logs WHERE level IN (SELECT UNNEST(?)) ORDER BY ts DESC LIMIT 300",
                      ({"INFO": ["INFO", "WARNING", "ERROR"], "WARNING": ["WARNING", "ERROR"], "ERROR": ["ERROR"]}[lv],))
    st.markdown("**System logs**")
    st.dataframe(lg, hide_index=True, width="stretch", height=300)

with tabs[7]:
    st.markdown((PROJECT_ROOT / "docs" / "LIMITATIONS.md").read_text() if (PROJECT_ROOT / "docs" / "LIMITATIONS.md").exists()
                else "See README.md → Data limitations.")
