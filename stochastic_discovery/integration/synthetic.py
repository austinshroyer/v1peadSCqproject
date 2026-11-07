"""Synthetic discovery benchmarks with KNOWN ground truth (deterministic per seed).

* ``planted``: R_{t+20} = 0.3·(SUE × RelVolume) + ε, noise scaled so the true
  signal's rank IC is ≈ ``target_ic``. Other horizons carry a proportional
  share of the effect with √h-scaled noise.
* ``null``: identical variables, labels are pure noise – nothing to find.

Both share variable names with the real registry (``sue``, ``rel_volume``,
``vol_60d``, …) plus pure-noise inputs, so the same grammar runs unchanged.
These datasets are for testing the engine only; they say nothing about markets.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from stochastic_discovery.expressions.context import CrossSection, EvalContext, build_prev_idx
from stochastic_discovery.integration.dataset import HORIZONS, Dataset, month_residuals

TRUE_FORMULA = "(mul rel_volume sue)"


def build_synthetic(kind: str = "planted", n_firms: int = 240, n_quarters: int = 36, seed: int = 7,
                    target_ic: float = 0.12, effect: float = 0.3, relvol_sigma: float = 0.9) -> Dataset:
    if kind not in ("planted", "null"):
        raise ValueError("kind must be 'planted' or 'null'")
    rng = np.random.default_rng(seed)
    base = np.datetime64("2010-01-01").astype(np.int64)
    rows = []
    sue_prev = np.zeros(n_firms)
    mcap = rng.normal(19.5, 1.0, n_firms)
    sector = rng.integers(0, 6, n_firms)
    for q in range(n_quarters):
        sue = 0.3 * sue_prev + rng.normal(0, 1, n_firms)
        sue_prev = sue
        mcap = mcap + rng.normal(0, 0.1, n_firms)
        day = base + q * 91 + rng.integers(20, 75, n_firms)
        for i in range(n_firms):
            rows.append((i, int(day[i]), sue[i], mcap[i], sector[i]))
    df = pd.DataFrame(rows, columns=["firm", "date", "sue", "log_mcap", "sector"]).sort_values(["date", "firm"])
    df = df.reset_index(drop=True)
    n = len(df)
    V = {
        "sue": df["sue"].to_numpy(),
        "rel_volume": np.exp(rng.normal(0, relvol_sigma, n)),
        "vol_60d": np.exp(rng.normal(np.log(0.03), 0.3, n)),
        "ret_20d": rng.normal(0, 0.1, n),
        "log_mcap": df["log_mcap"].to_numpy(),
        "spread_20d": np.full(n, 0.01),
        "noise_a": rng.normal(0, 1, n),
        "noise_b": rng.normal(0, 1, n),
        "noise_c": rng.standard_t(4, n),
        "is_amc": (rng.random(n) < 0.5).astype(float),
    }
    V["ear"] = 0.02 * V["sue"] + rng.normal(0, 0.05, n)
    dates = df["date"].to_numpy()
    dts = pd.to_datetime(dates, unit="D")
    month = (dts.year * 12 + dts.month - 1).to_numpy()
    hivol_by_month = {m: float(rng.random() < 0.4) for m in np.unique(month)}
    V["mkt_hivol"] = np.array([hivol_by_month[m] for m in month])

    s = V["sue"] * V["rel_volume"]
    sd_s = float(np.std(s))
    sigma = effect * sd_s * np.sqrt(1 / target_ic ** 2 - 1)
    labels, label_end = {}, {}
    for h in HORIZONS:
        eps = rng.normal(0, sigma * np.sqrt(h / 20), n)
        y = (effect * s * min(h, 20) / 20 if kind == "planted" else 0.0) + eps
        labels[h] = 0.05 * y  # return-like scale
        label_end[h] = dates + int(np.ceil(h * 1.45)) + 2
    prev_idx = build_prev_idx(df["firm"].to_numpy(), dates)
    cs = CrossSection(dates, np.ones(n, dtype=bool), 90, 10)
    size_r = cs.rank(V["log_mcap"])
    size_bucket = np.where(np.isfinite(size_r), np.minimum((np.nan_to_num(size_r) * 3).astype(int), 2), -1)
    ctx = EvalContext(n, V, prev_idx, cs, df["sector"].to_numpy().astype(np.int64), size_bucket.astype(np.int64))
    comp = 0.5 * (V["sue"] - V["sue"].mean()) / V["sue"].std() + 0.5 * (V["ear"] - V["ear"].mean()) / V["ear"].std()
    eval_mask = np.ones(n, dtype=bool)
    resid = {h: month_residuals(labels[h], comp, month, eval_mask) for h in HORIZONS}
    types = {k: ("bool" if k in ("is_amc", "mkt_hivol") else "num") for k in V}
    cats = {"sue": "earnings", "ear": "announcement", "rel_volume": "announcement", "vol_60d": "volatility",
            "ret_20d": "price", "log_mcap": "company", "spread_20d": "liquidity", "noise_a": "noise",
            "noise_b": "noise", "noise_c": "noise", "is_amc": "earnings", "mkt_hivol": "market"}
    frame = pd.DataFrame({"event_id": [f"syn_{i}" for i in range(n)], "ticker": "F" + df["firm"].astype(str),
                          "cik": df["firm"], "decision_date": dts, "sector": "S" + df["sector"].astype(str)})
    ds = Dataset(
        name=f"synthetic_{kind}", frame=frame, ctx=ctx, var_types=types, var_category=cats, labels=labels,
        label_end=label_end, resid=resid, eval_mask=eval_mask, dates=dates, month=month, year=dts.year.to_numpy(),
        cost_rt=np.full(n, 0.004), refs={"SUE": V["sue"], "EAR": V["ear"], "composite": comp,
                                         "log_mcap": V["log_mcap"], "vol_60d": V["vol_60d"], "ret_60d": V["ret_20d"]},
        regimes={"hivol": V["mkt_hivol"], "bull": 1 - V["mkt_hivol"]},
        holdout_start=int(dates.max() - 730),
        meta={"synthetic": kind, "seed": seed, "true_formula": TRUE_FORMULA if kind == "planted" else None,
              "target_ic": target_ic, "n_events": int(n), "data_version": f"synthetic-{kind}-{seed}"},
    )
    ds.meta["dataset_hash"] = ds.fingerprint_hash()
    return ds
