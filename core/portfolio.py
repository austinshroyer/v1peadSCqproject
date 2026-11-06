"""Portfolio construction: inverse-volatility sizing with hard constraints.

For a candidate i entering today:

    w_i = min( max_position_weight,  (σ_ref / σ_i) / target_holdings ) × risk_size_multiplier

σ_i is the stock's 60-day daily return stdev; σ_ref is the median σ of the
qualifying announcements in the trailing standardisation window (point-in-
time), so a "typical" stock receives 1/target_holdings of sleeve equity and
weights are ∝ 1/σ_i. Then, in order:

  1. liquidity  – notional ≤ max_adv_participation × ADV20
  2. sector     – sector weight after the trade ≤ max_sector_weight
  3. count      – total holdings ≤ max_holdings
  4. cash       – no leverage: notional + estimated costs ≤ available cash
  5. minimum    – positions below min_position_dollars are skipped

Because each position is sized as a fraction of equity, the book naturally
holds cash when fewer than ~target_holdings names qualify.

``target_weights`` produces the full target portfolio for display/paper
trading using the same rule.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config.settings import StrategyConfig


@dataclass
class SizedEntry:
    ticker: str
    event_id: str
    notional: float
    target_weight: float
    raw_weight: float
    binding: list[str] = field(default_factory=list)


def size_entries(cands: pd.DataFrame, equity: float, cash: float, sector_weights: dict[str, float],
                 n_current: int, cfg: StrategyConfig, size_mult: float = 1.0,
                 est_cost_bps: float = 50.0) -> list[SizedEntry]:
    """cands columns: ticker, event_id, vol60, adv20, sector, composite, ref_vol (optional)."""
    out: list[SizedEntry] = []
    if cands is None or cands.empty or equity <= 0:
        return out
    sector_w = dict(sector_weights)
    cash_left = float(cash)
    n = n_current
    for r in cands.sort_values("composite", ascending=False).itertuples():
        if n >= cfg.max_holdings:
            break
        binding: list[str] = []
        vol = getattr(r, "vol60", np.nan)
        ref = getattr(r, "ref_vol", np.nan)
        if not np.isfinite(vol) or vol <= 0:
            continue  # cannot size without a volatility estimate
        if not np.isfinite(ref) or ref <= 0:
            ref = vol
        w_raw = (ref / vol) / cfg.target_holdings
        w = min(w_raw, cfg.max_position_weight)
        if w < w_raw:
            binding.append("max_position_weight")
        w *= size_mult
        if size_mult < 1:
            binding.append(f"risk_size_mult={size_mult:g}")
        notional = w * equity
        adv = getattr(r, "adv20", np.nan)
        if np.isfinite(adv) and adv > 0:
            cap = cfg.max_adv_participation * adv
            if notional > cap:
                notional = cap
                binding.append("adv_participation")
        else:
            continue
        sec = r.sector or "Unknown"
        room = cfg.max_sector_weight * equity - sector_w.get(sec, 0.0) * equity
        if notional > room:
            notional = max(0.0, room)
            binding.append("sector_cap")
        max_cash = cash_left / (1 + est_cost_bps / 1e4)
        if notional > max_cash:
            notional = max(0.0, max_cash)
            binding.append("cash")
        if notional < cfg.min_position_dollars:
            continue
        out.append(SizedEntry(r.ticker, r.event_id, float(notional), float(notional / equity), float(w_raw), binding))
        sector_w[sec] = sector_w.get(sec, 0.0) + notional / equity
        cash_left -= notional * (1 + est_cost_bps / 1e4)
        n += 1
    return out


def sector_exposure(positions_value: dict[str, float], sectors: dict[str, str], equity: float) -> dict[str, float]:
    out: dict[str, float] = {}
    if equity <= 0:
        return out
    for t, v in positions_value.items():
        s = sectors.get(t, "Unknown") or "Unknown"
        out[s] = out.get(s, 0.0) + v / equity
    return out
