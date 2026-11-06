"""Performance statistics for backtests and paper trading."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.universe import MCAP_BUCKETS

TRADING_DAYS = 252


def _ann_return(total: float, years: float) -> float:
    if years <= 0 or total <= -1:
        return float("nan")
    return (1 + total) ** (1 / years) - 1


def equity_metrics(eq: pd.Series, rf: float = 0.0) -> dict:
    eq = eq.dropna()
    if len(eq) < 2:
        return {}
    rets = eq.pct_change().dropna()
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    total = eq.iloc[-1] / eq.iloc[0] - 1
    vol = rets.std(ddof=1) * np.sqrt(TRADING_DAYS)
    ex = rets - rf / TRADING_DAYS
    sharpe = ex.mean() / rets.std(ddof=1) * np.sqrt(TRADING_DAYS) if rets.std(ddof=1) > 0 else float("nan")
    downside = rets[rets < 0].std(ddof=1) * np.sqrt(TRADING_DAYS)
    dd = eq / eq.cummax() - 1
    cagr = _ann_return(total, years)
    return {
        "total_return": float(total), "cagr": float(cagr), "ann_vol": float(vol), "sharpe": float(sharpe),
        "sortino": float(ex.mean() * TRADING_DAYS / downside) if downside and downside > 0 else float("nan"),
        "max_drawdown": float(dd.min()), "calmar": float(cagr / abs(dd.min())) if dd.min() < 0 else float("nan"),
        "years": float(years), "n_days": int(len(rets)), "skew": float(rets.skew()), "kurtosis": float(rets.kurt() + 3),
        "best_day": float(rets.max()), "worst_day": float(rets.min()),
    }


def annual_returns(eq: pd.Series, bench: pd.Series | None = None) -> pd.DataFrame:
    eq = eq.dropna()
    yr = eq.groupby(eq.index.year).agg(["first", "last"])
    # use previous year's last value as the base so years chain correctly
    prev_last = yr["last"].shift(1).fillna(yr["first"])
    out = pd.DataFrame({"strategy": yr["last"] / prev_last - 1})
    if bench is not None and len(bench.dropna()):
        b = bench.dropna().groupby(bench.dropna().index.year).agg(["first", "last"])
        bprev = b["last"].shift(1).fillna(b["first"])
        out["benchmark"] = (b["last"] / bprev - 1).reindex(out.index)
        out["excess"] = out["strategy"] - out["benchmark"]
    out.index.name = "year"
    return out


def trade_metrics(trades: pd.DataFrame) -> dict:
    if trades is None or trades.empty:
        return {"n_trades": 0}
    t = trades
    return {
        "n_trades": int(len(t)),
        "hit_rate": float((t["net_pnl"] > 0).mean()),
        "avg_trade_return": float(t["net_return"].mean()),
        "median_trade_return": float(t["net_return"].median()),
        "avg_gross_trade_return": float(t["gross_return"].mean()),
        "avg_excess_trade_return": float((t["net_return"] - t["benchmark_return"]).mean()),
        "avg_holding_days": float(t["holding_days"].mean()),
        "total_costs": float((t["entry_cost"] + t["exit_cost"]).sum()),
        "avg_cost_bps_roundtrip": float(((t["entry_cost"] + t["exit_cost"]) / t["entry_notional"]).mean() * 1e4),
        "profit_factor": float(t.loc[t["net_pnl"] > 0, "net_pnl"].sum() / -t.loc[t["net_pnl"] < 0, "net_pnl"].sum())
        if (t["net_pnl"] < 0).any() else float("nan"),
        "share_spread_assumed": float((t["spread_source"] == "assumed").mean()) if "spread_source" in t else float("nan"),
    }


def benchmark_relative(eq: pd.Series, bench: pd.Series) -> dict:
    df = pd.concat([eq.rename("s"), bench.rename("b")], axis=1).dropna()
    if len(df) < 30:
        return {}
    r = df.pct_change().dropna()
    cov = np.cov(r["s"], r["b"])
    beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else float("nan")
    alpha_d = r["s"].mean() - beta * r["b"].mean()
    active = r["s"] - r["b"]
    te = active.std(ddof=1) * np.sqrt(TRADING_DAYS)
    years = (df.index[-1] - df.index[0]).days / 365.25
    b_total = df["b"].iloc[-1] / df["b"].iloc[0] - 1
    s_total = df["s"].iloc[-1] / df["s"].iloc[0] - 1
    return {
        "benchmark_total_return": float(b_total), "benchmark_cagr": float(_ann_return(b_total, years)),
        "excess_cagr": float(_ann_return(s_total, years) - _ann_return(b_total, years)),
        "beta": float(beta), "alpha_ann": float(alpha_d * TRADING_DAYS),
        "tracking_error": float(te), "information_ratio": float(active.mean() * TRADING_DAYS / te) if te > 0 else float("nan"),
        "correlation": float(r["s"].corr(r["b"])),
    }


def exposure_metrics(equity_df: pd.DataFrame, trades: pd.DataFrame | None = None) -> dict:
    e = equity_df
    exp = (e["positions_value"] / e["equity"]).replace([np.inf, -np.inf], np.nan)
    out = {"avg_exposure": float(exp.mean()), "avg_positions": float(e["n_positions"].mean()),
           "max_positions": int(e["n_positions"].max()), "pct_days_invested": float((e["n_positions"] > 0).mean())}
    if trades is not None and not trades.empty and len(e) > 1:
        years = (e.index[-1] - e.index[0]).days / 365.25
        traded = trades["entry_notional"].sum() + trades["exit_notional"].sum()
        out["annual_turnover"] = float(traded / 2 / e["equity"].mean() / years) if years > 0 else float("nan")
    return out


def bucket_performance(trades: pd.DataFrame) -> pd.DataFrame:
    if trades is None or trades.empty:
        return pd.DataFrame()
    order = [b[2] for b in MCAP_BUCKETS] + ["unknown"]
    g = trades.groupby("mcap_bucket").agg(n_trades=("net_pnl", "size"), net_pnl=("net_pnl", "sum"),
                                         avg_return=("net_return", "mean"), hit_rate=("net_pnl", lambda x: (x > 0).mean()),
                                         avg_excess=("benchmark_return", lambda x: np.nan))
    g["avg_excess"] = trades.assign(ex=trades["net_return"] - trades["benchmark_return"]).groupby("mcap_bucket")["ex"].mean()
    return g.reindex([o for o in order if o in g.index])


def yearly_profit_share(trades: pd.DataFrame) -> pd.Series:
    if trades is None or trades.empty:
        return pd.Series(dtype=float)
    pnl = trades.groupby(pd.to_datetime(trades["exit_date"]).dt.year)["net_pnl"].sum()
    total_pos = pnl[pnl > 0].sum()
    return pnl / total_pos if total_pos > 0 else pnl * np.nan


def full_report(equity_df: pd.DataFrame, trades: pd.DataFrame, rf: float = 0.0) -> dict:
    eq = equity_df["equity"]
    m = equity_metrics(eq, rf)
    gross = equity_metrics(equity_df["gross_equity"], rf)
    m["gross_cagr"] = gross.get("cagr")
    m["gross_sharpe"] = gross.get("sharpe")
    m["gross_total_return"] = gross.get("total_return")
    m.update(trade_metrics(trades))
    m.update(benchmark_relative(eq, equity_df["benchmark"]))
    m.update(exposure_metrics(equity_df, trades))
    share = yearly_profit_share(trades)
    m["max_year_profit_share"] = float(share.max()) if len(share.dropna()) else float("nan")
    return m
