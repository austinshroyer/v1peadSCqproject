"""Transaction-cost model.

    Cost_bps = ½·Spread_bps + k · σ_daily · sqrt(Q / ADV) · 10⁴      (× cost_multiplier)
             + commission (per share, converted to bps)

* Spread: 20-day mean Corwin–Schultz (2012) high/low estimator (no quote data
  is available for free). When it cannot be estimated (missing H/L, too few
  observations), the explicit ``default_spread_bps`` assumption is used and the
  fill is tagged ``spread_source='assumed'`` – never silently zero.
* Impact: square-root law with k≈1, σ_daily = 60-day return stdev, Q = order
  notional, ADV = 20-day average dollar volume. Missing σ/ADV → conservative
  assumptions (σ=4%, participation capped at 10%) tagged ``impact_source``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ASSUMED_DAILY_VOL = 0.04
ASSUMED_PARTICIPATION = 0.10


@dataclass
class CostEstimate:
    spread_bps: float
    impact_bps: float
    commission_bps: float
    total_bps: float
    total_dollars: float
    spread_source: str
    impact_source: str


def estimate_cost(notional: float, price: float, cs_spread: float, vol_daily: float, adv: float,
                  impact_k: float = 1.0, default_spread_bps: float = 60.0, commission_per_share: float = 0.0,
                  multiplier: float = 1.0) -> CostEstimate:
    notional = abs(float(notional))
    if notional <= 0:
        return CostEstimate(0, 0, 0, 0, 0, "n/a", "n/a")
    if cs_spread is not None and np.isfinite(cs_spread) and cs_spread >= 0:
        spread_bps = float(cs_spread) * 1e4
        spread_src = "corwin_schultz"
    else:
        spread_bps = float(default_spread_bps)
        spread_src = "assumed"
    if vol_daily is not None and np.isfinite(vol_daily) and vol_daily > 0 and adv is not None and np.isfinite(adv) and adv > 0:
        impact = impact_k * vol_daily * np.sqrt(notional / adv)
        impact_src = "model"
    else:
        v = vol_daily if (vol_daily is not None and np.isfinite(vol_daily) and vol_daily > 0) else ASSUMED_DAILY_VOL
        impact = impact_k * v * np.sqrt(ASSUMED_PARTICIPATION)
        impact_src = "assumed"
    impact_bps = float(impact * 1e4)
    comm_bps = 0.0
    if commission_per_share and price and price > 0:
        comm_bps = commission_per_share * (notional / price) / notional * 1e4
    total_bps = (0.5 * spread_bps + impact_bps) * multiplier + comm_bps
    return CostEstimate(0.5 * spread_bps * multiplier, impact_bps * multiplier, comm_bps, total_bps,
                        notional * total_bps / 1e4, spread_src, impact_src)
