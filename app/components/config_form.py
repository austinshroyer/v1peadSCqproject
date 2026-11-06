"""Strategy-parameter form shared by Strategy Research and Paper Trading."""
from __future__ import annotations

import streamlit as st

from config.settings import StrategyConfig


def strategy_form(cfg: StrategyConfig, key: str = "cfgform") -> StrategyConfig | None:
    """Render the full parameter form. Returns a new config when submitted, else None."""
    with st.form(key):
        st.markdown("**Signal**")
        c1, c2, c3, c4 = st.columns(4)
        mode = c1.selectbox("Signal mode", ["composite", "sue_only", "ear_only"],
                            index=["composite", "sue_only", "ear_only"].index(cfg.signal_mode))
        sw = c2.number_input("SUE weight", 0.0, 1.0, float(cfg.sue_weight), 0.05)
        ew = c3.number_input("EAR weight", 0.0, 1.0, float(cfg.ear_weight), 0.05)
        pctl = c4.number_input("Entry percentile", 0.5, 0.99, float(cfg.entry_percentile), 0.01,
                               help="0.90 = top decile of the rolling-window composite distribution")
        c1, c2, c3, c4 = st.columns(4)
        win = c1.number_input("Standardisation window (days)", 30, 365, int(cfg.standardization_window_days), 15)
        mino = c2.number_input("Min prior YoY EPS changes", 2, 8, int(cfg.min_eps_observations), 1,
                               help="Minimum number of the last 8 YoY EPS changes required for drift/σ")
        minw = c3.number_input("Min announcements in window", 5, 200, int(cfg.min_window_obs), 5)
        floor = c4.number_input("SUE σ floor ($/sh)", 0.0, 0.5, float(cfg.sue_sigma_floor), 0.005, format="%.3f")

        st.markdown("**Universe**")
        c1, c2, c3, c4, c5 = st.columns(5)
        mn = c1.number_input("Min mcap ($M)", 1.0, 10000.0, cfg.min_market_cap / 1e6, 10.0)
        mx = c2.number_input("Max mcap ($M)", 10.0, 50000.0, cfg.max_market_cap / 1e6, 100.0)
        px = c3.number_input("Min price ($)", 0.0, 100.0, float(cfg.min_price), 0.5)
        adv = c4.number_input("Min ADV ($K)", 0.0, 100000.0, cfg.min_adv_dollars / 1e3, 50.0)
        um = c5.selectbox("Universe mode", ["approximate", "strict"], index=["approximate", "strict"].index(cfg.universe_mode),
                          help="strict: exclude events without a point-in-time share count. approximate: fall back "
                               "to the earliest later-reported share count (flagged).")

        st.markdown("**Vendor data – Financial Modeling Prep (CapEdge's data vendor; used only if collected)**")
        c1, c2, c3, c4, c5 = st.columns(5)
        ss_opts = ["auto", "sec_sic", "fmp"]
        secsrc = c1.selectbox("Sector source", ss_opts, index=ss_opts.index(cfg.sector_source),
                              help="auto = FMP sector when available, else SEC SIC-derived")
        exfmp = c2.checkbox("Exclude FMP ETF/ADR/fund flags", cfg.exclude_fmp_flagged_types)
        ucal = c3.checkbox("Use FMP calendar for exits", cfg.use_fmp_calendar,
                           help="Only snapshots fetched before the decision close are used (point-in-time).")
        mfb = c4.checkbox("FMP market-cap fallback", cfg.mcap_fallback_fmp, help="Approximate universe mode only.")
        udates = c5.checkbox("FMP dates override EDGAR", cfg.use_fmp_announcement_dates,
                             help="Opt-in. When the vendor date is earlier, availability = end of that date (20:00 NY).")

        st.markdown("**Holding, sizing & costs**")
        c1, c2, c3, c4, c5 = st.columns(5)
        hold = c1.number_input("Holding days", 5, 120, int(cfg.holding_days), 5)
        cap = c2.number_input("Initial capital ($)", 10_000.0, 1e9, float(cfg.initial_capital), 100_000.0)
        tgt = c3.number_input("Target holdings", 5, 100, int(cfg.target_holdings), 1)
        mxh = c4.number_input("Max holdings", 5, 150, int(cfg.max_holdings), 1)
        mpw = c5.number_input("Max position wt", 0.005, 0.2, float(cfg.max_position_weight), 0.005, format="%.3f")
        c1, c2, c3, c4, c5 = st.columns(5)
        advp = c1.number_input("Max % of ADV", 0.005, 0.5, float(cfg.max_adv_participation), 0.005, format="%.3f")
        sec = c2.number_input("Max sector wt", 0.05, 1.0, float(cfg.max_sector_weight), 0.05)
        k = c3.number_input("Impact k", 0.0, 5.0, float(cfg.impact_k), 0.1)
        dsp = c4.number_input("Assumed spread (bps)", 0.0, 1000.0, float(cfg.default_spread_bps), 5.0,
                              help="Used only when Corwin–Schultz cannot be estimated; such fills are flagged.")
        cm = c5.number_input("Cost multiplier", 0.0, 5.0, float(cfg.cost_multiplier), 0.25)
        c1, c2, c3, c4, c5 = st.columns(5)
        comm = c1.number_input("Commission $/share", 0.0, 0.05, float(cfg.commission_per_share), 0.001, format="%.3f")
        pre = c2.checkbox("Exit before next earnings", cfg.exit_before_next_earnings)
        ovl = c3.checkbox("Risk overlays", cfg.enable_risk_overlays)
        slp = c4.number_input("Stop-loss % (0 = off, experimental)", 0.0, 0.9, float(cfg.stop_loss_pct or 0.0), 0.05)
        epm = c5.selectbox("Entry price", ["open", "vwap_proxy"], index=["open", "vwap_proxy"].index(cfg.entry_price_mode))
        ok = st.form_submit_button("Apply parameters", type="primary")
    if not ok:
        return None
    new = cfg.replace(signal_mode=mode, sue_weight=sw, ear_weight=ew, entry_percentile=pctl,
                      standardization_window_days=int(win), min_eps_observations=int(mino), min_window_obs=int(minw),
                      sue_sigma_floor=floor, min_market_cap=mn * 1e6, max_market_cap=mx * 1e6, min_price=px,
                      min_adv_dollars=adv * 1e3, universe_mode=um, holding_days=int(hold), initial_capital=cap,
                      target_holdings=int(tgt), max_holdings=int(mxh), max_position_weight=mpw,
                      max_adv_participation=advp, max_sector_weight=sec, impact_k=k, default_spread_bps=dsp,
                      cost_multiplier=cm, commission_per_share=comm, exit_before_next_earnings=pre,
                      enable_risk_overlays=ovl, stop_loss_pct=(slp or None), entry_price_mode=epm,
                      sector_source=secsrc, exclude_fmp_flagged_types=exfmp, use_fmp_calendar=ucal,
                      mcap_fallback_fmp=mfb, use_fmp_announcement_dates=udates)
    errs = new.validate()
    if errs:
        st.error("; ".join(errs))
        return None
    return new
