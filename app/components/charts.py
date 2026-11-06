"""Plotly chart helpers using the validated reference palette.

Color jobs: categorical series use the fixed slot order (strategy = slot 1
blue, benchmark = slot 2 orange, gross = slot 3 aqua …); status colors are
reserved for risk state; diverging = blue↔red with a gray midpoint. Light
and dark steps are selected per theme (not an automatic flip).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

SERIES = {
    "dark": ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"],
    "light": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"],
}
CHROME = {
    "dark": {"surface": "rgba(0,0,0,0)", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781", "grid": "#2c2c2a",
             "axis": "#383835", "mid": "#383835"},
    "light": {"surface": "rgba(0,0,0,0)", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781", "grid": "#e1e0d9",
              "axis": "#c3c2b7", "mid": "#f0efec"},
}
STATUS = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"}
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def theme() -> str:
    try:
        t = st.context.theme.type
        return "light" if t == "light" else "dark"
    except Exception:
        return "dark"


def S(i: int) -> str:
    return SERIES[theme()][i % 8]


def base_layout(fig: go.Figure, title: str | None = None, height: int = 340, yfmt: str | None = None,
                legend: bool = True) -> go.Figure:
    c = CHROME[theme()]
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=c["ink"]), x=0, xanchor="left") if title else None,
        height=height, margin=dict(l=8, r=8, t=40 if title else 12, b=8),
        paper_bgcolor=c["surface"], plot_bgcolor=c["surface"],
        font=dict(family=FONT, size=12, color=c["ink2"]),
        hovermode="x unified", showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, font=dict(color=c["ink2"]),
                    bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(font=dict(family=FONT)),
    )
    fig.update_xaxes(showgrid=False, linecolor=c["axis"], tickfont=dict(color=c["muted"]), zeroline=False,
                     showspikes=True, spikemode="across", spikethickness=1, spikecolor=c["axis"])
    fig.update_yaxes(gridcolor=c["grid"], gridwidth=1, linecolor=c["axis"], tickfont=dict(color=c["muted"]),
                     zeroline=False, tickformat=yfmt)
    return fig


def equity_chart(series: dict[str, pd.Series], title: str = "Equity (indexed to 100)", height: int = 340,
                 index: bool = True) -> go.Figure:
    fig = go.Figure()
    for i, (name, s) in enumerate(series.items()):
        s = s.dropna()
        if s.empty:
            continue
        y = s / s.iloc[0] * 100 if index else s
        fig.add_trace(go.Scatter(x=s.index, y=y, name=name, mode="lines", line=dict(width=2, color=S(i)),
                                 hovertemplate="%{y:,.1f}<extra>" + name + "</extra>"))
    return base_layout(fig, title, height, legend=len(series) > 1)


def drawdown_chart(eq: pd.Series, title: str = "Drawdown", height: int = 220, thresholds=(0.12, 0.20)) -> go.Figure:
    dd = eq / eq.cummax() - 1
    fig = go.Figure(go.Scatter(x=dd.index, y=dd, mode="lines", line=dict(width=2, color=S(0)), fill="tozeroy",
                               fillcolor="rgba(57,135,229,0.15)", name="Drawdown",
                               hovertemplate="%{y:.1%}<extra>Drawdown</extra>"))
    c = CHROME[theme()]
    for th, col, lbl in ((thresholds[0], STATUS["warning"], "▲ reduce sizes"), (thresholds[1], STATUS["critical"], "■ stop entries")):
        fig.add_hline(y=-th, line=dict(color=col, width=1, dash="dot"),
                      annotation=dict(text=f"{lbl} (−{th:.0%})", font=dict(size=10, color=c["ink2"]), xanchor="left", x=0))
    return base_layout(fig, title, height, yfmt=".0%", legend=False)


def bar_chart(x, y, title: str | None = None, height: int = 280, yfmt: str | None = None, diverging: bool = True,
              names: str = "") -> go.Figure:
    y = pd.Series(list(y), dtype=float)
    if diverging:
        colors = [S(0) if (v >= 0) else S(7) for v in y.fillna(0)]
    else:
        colors = S(0)
    fig = go.Figure(go.Bar(x=list(x), y=y, marker=dict(color=colors, line=dict(width=0)), name=names,
                           hovertemplate="%{x}: %{y" + (":" + yfmt if yfmt else "") + "}<extra></extra>"))
    fig.update_traces(marker_cornerradius=4)
    return base_layout(fig, title, height, yfmt=yfmt, legend=False)


def grouped_bars(df: pd.DataFrame, x: str, cols: list[str], title: str | None = None, height: int = 300,
                 yfmt: str | None = None) -> go.Figure:
    fig = go.Figure()
    for i, c in enumerate(cols):
        fig.add_trace(go.Bar(x=df[x].astype(str), y=df[c], name=c, marker=dict(color=S(i), line=dict(width=0)),
                             hovertemplate="%{y" + (":" + yfmt if yfmt else "") + "}<extra>" + c + "</extra>"))
    fig.update_traces(marker_cornerradius=4)
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
    return base_layout(fig, title, height, yfmt=yfmt, legend=len(cols) > 1)


def histogram(values: pd.Series, title: str | None = None, height: int = 260, xfmt: str | None = None,
              nbins: int = 40) -> go.Figure:
    fig = go.Figure(go.Histogram(x=values.dropna(), nbinsx=nbins, marker=dict(color=S(0), line=dict(width=1,
                                 color="rgba(0,0,0,0.0)")), hovertemplate="%{x}: %{y}<extra></extra>"))
    fig.update_xaxes(tickformat=xfmt)
    fig.update_layout(bargap=0.06)
    return base_layout(fig, title, height, legend=False)


def scatter(df: pd.DataFrame, x: str, y: str, color: str | None = None, title: str | None = None, height: int = 320,
            hover: list[str] | None = None) -> go.Figure:
    fig = go.Figure()
    groups = [(None, df)] if color is None else list(df.groupby(color))[:3]
    for i, (name, g) in enumerate(groups):
        text = g[hover].astype(str).agg(" | ".join, axis=1) if hover else None
        fig.add_trace(go.Scatter(x=g[x], y=g[y], mode="markers", name=str(name) if name is not None else y,
                                 marker=dict(size=8, color=S(i), opacity=0.75, line=dict(width=1, color="rgba(0,0,0,0.4)")),
                                 text=text, hovertemplate="%{text}<br>" + x + "=%{x:.2f}<br>" + y + "=%{y:.2f}<extra></extra>"))
    fig.update_layout(hovermode="closest")
    return base_layout(fig, title, height, legend=color is not None)


def heatmap(corr: pd.DataFrame, title: str | None = None, height: int = 380) -> go.Figure:
    c = CHROME[theme()]
    scale = [[0, S(7)], [0.5, c["mid"]], [1, S(0)]]
    fig = go.Figure(go.Heatmap(z=corr.values, x=list(corr.columns), y=list(corr.index), zmin=-1, zmax=1,
                               colorscale=scale, xgap=2, ygap=2, text=np.round(corr.values, 2),
                               texttemplate="%{text}", hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>"))
    fig.update_layout(hovermode="closest")
    return base_layout(fig, title, height, legend=False)


def sector_bars(weights: dict[str, float], cap: float = 0.25, title: str = "Sector exposure", height: int = 280) -> go.Figure:
    s = pd.Series(weights).sort_values()
    colors = [STATUS["critical"] if v > cap else (STATUS["warning"] if v > cap * 0.8 else S(0)) for v in s]
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker=dict(color=colors, line=dict(width=0)),
                           hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    fig.add_vline(x=cap, line=dict(color=STATUS["critical"], width=1, dash="dot"),
                  annotation=dict(text=f"cap {cap:.0%}", font=dict(size=10)))
    fig.update_traces(marker_cornerradius=4)
    fig.update_layout(hovermode="closest")
    return base_layout(fig, title, height, yfmt=None, legend=False).update_xaxes(tickformat=".0%")
