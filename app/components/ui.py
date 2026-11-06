"""Layout primitives: terminal-style CSS, banners, KPI tiles, status badges, formatting."""
from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from app.components import state

STATUS_COLORS = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"}
RISK_STATUS_STYLE = {
    "NORMAL": ("good", "●", "Normal"),
    "REDUCED": ("warning", "▲", "Reduced exposure"),
    "PAUSED": ("serious", "❚❚", "Paused"),
    "NO_NEW_ENTRIES": ("serious", "■", "No new entries"),
    "HALTED": ("critical", "✖", "Halted"),
    "RUNNING": ("good", "●", "Running"),
}

CSS = """
<style>
:root { --pead-mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
.block-container { padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1500px; }
h1, h2, h3 { letter-spacing: -0.01em; }
h1 { font-size: 1.55rem !important; }
h2 { font-size: 1.2rem !important; }
h3 { font-size: 1.02rem !important; }
div[data-testid="stMetricValue"] { font-size: 1.25rem; font-variant-numeric: tabular-nums; }
div[data-testid="stMetricLabel"] p { font-size: 0.72rem; text-transform: uppercase; letter-spacing: .06em; opacity: .75; }
div[data-testid="stMetric"] { border: 1px solid rgba(127,127,127,.18); border-radius: 6px; padding: 8px 12px; }
.pead-banner { border-radius: 6px; padding: 8px 14px; margin-bottom: 10px; font-size: .86rem; border: 1px solid; }
.pead-banner.demo { background: rgba(250,178,25,.10); border-color: rgba(250,178,25,.55); }
.pead-banner.real { background: rgba(57,135,229,.08); border-color: rgba(57,135,229,.45); }
.pead-badge { display:inline-flex; align-items:center; gap:6px; padding:2px 10px; border-radius: 999px;
  font-size:.78rem; font-weight:600; border:1px solid rgba(127,127,127,.35); }
.pead-dot { width:9px; height:9px; border-radius:50%; display:inline-block; }
.pead-note { font-size:.8rem; opacity:.75; }
.pead-kv { font-family: var(--pead-mono); font-size: .82rem; }
section[data-testid="stSidebar"] .pead-side-title { font-weight:700; letter-spacing:.04em; font-size:.95rem; }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def mode_banner() -> None:
    if state.data_mode() == "DEMO":
        st.markdown('<div class="pead-banner demo">▲ <b>DEMO MODE – SYNTHETIC DATA.</b> Tickers prefixed '
                    '<code>DMO</code> are generated; the data contains an injected drift by construction. Nothing on '
                    'this screen is market data or evidence about real markets.</div>', unsafe_allow_html=True)
    else:
        last = state.meta("last_price_update", "never")
        st.markdown(f'<div class="pead-banner real">● <b>REAL DATA</b> (SEC EDGAR + Yahoo Finance). '
                    f'Last price update: <code>{str(last)[:19]}</code>. Historical results carry survivorship bias '
                    '(delisted companies are missing).</div>', unsafe_allow_html=True)


def status_badge(status: str, label: str | None = None) -> str:
    kind, icon, text = RISK_STATUS_STYLE.get(status, ("warning", "?", status))
    color = STATUS_COLORS[kind]
    return (f'<span class="pead-badge"><span class="pead-dot" style="background:{color}"></span>'
            f'{icon} {label or text}</span>')


def header(title: str, subtitle: str | None = None) -> None:
    inject_css()
    st.title(title)
    if subtitle:
        st.caption(subtitle)
    mode_banner()


# ---- formatting -----------------------------------------------------------
def _bad(x) -> bool:
    return x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))) or (
        not isinstance(x, (int, float)) and pd.isna(x))


def pct(x, d: int = 1, sign: bool = False) -> str:
    if _bad(x):
        return "–"
    return f"{x:+.{d}%}" if sign else f"{x:.{d}%}"


def num(x, d: int = 2) -> str:
    return "–" if _bad(x) else f"{x:,.{d}f}"


def money(x, d: int = 0) -> str:
    if _bad(x):
        return "–"
    return f"-${abs(x):,.{d}f}" if x < 0 else f"${x:,.{d}f}"


def big_money(x) -> str:
    if _bad(x):
        return "–"
    a = abs(x)
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if a >= div:
            return f"{'-' if x < 0 else ''}${a / div:,.2f}{suf}"
    return money(x)


def empty_state(msg: str, hint: str | None = None) -> None:
    st.info(msg + (f"\n\n{hint}" if hint else ""))
