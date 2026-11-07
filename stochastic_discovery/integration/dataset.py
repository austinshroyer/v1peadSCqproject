"""The in-memory research dataset shared by evolution, novelty search and validation.

Rows are earnings events sorted by decision date. The grammar sees ONLY
``ctx.variables`` (decision-time information). Labels – forward
benchmark-excess returns for each horizon – live in a separate structure that
no operator can reach.

Period split (non-negotiable):

* ``holdout_start`` = last decision date − 2 years (same rule as the AI
  Research Lab). Evolution, novelty and every pre-holdout validation stage use
  ``discovery_rows(h)`` only: eligible events whose label window ENDS before
  ``holdout_start − embargo``. Holdout rows are used exactly once per candidate,
  by the one-shot holdout stage.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from stochastic_discovery.expressions.context import EvalContext

HORIZONS = (5, 10, 20, 40, 60)


@dataclass
class Dataset:
    name: str
    frame: pd.DataFrame  # display/bookkeeping columns: event_id, ticker, decision_date, sector, …
    ctx: EvalContext
    var_types: dict[str, str]
    var_category: dict[str, str]
    labels: dict[int, np.ndarray]
    label_end: dict[int, np.ndarray]  # int day numbers
    resid: dict[int, np.ndarray]  # labels residualised on the PEAD composite (per-month OLS)
    eval_mask: np.ndarray  # eligible (tradeable, qualifying) observations
    dates: np.ndarray  # int day numbers (decision date)
    month: np.ndarray  # int year*12+month-1
    year: np.ndarray
    cost_rt: np.ndarray  # estimated round-trip cost in return units
    refs: dict[str, np.ndarray]  # existing PEAD signals & style exposures for fingerprints/independence
    regimes: dict[str, np.ndarray]  # name -> 0/1 float (NaN unknown)
    holdout_start: int
    embargo_days: int = 7  # ≈ 5 trading sessions
    meta: dict = field(default_factory=dict)
    coverage: pd.DataFrame | None = None
    _rows: dict = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------
    @property
    def n(self) -> int:
        return self.ctx.n

    @property
    def horizons(self) -> tuple[int, ...]:
        return tuple(sorted(self.labels))

    def discovery_rows(self, h: int) -> np.ndarray:
        k = ("disc", h)
        if k not in self._rows:
            ok = self.eval_mask & np.isfinite(self.labels[h]) & (self.label_end[h] < self.holdout_start - self.embargo_days)
            idx = np.flatnonzero(ok)
            self._rows[k] = idx[np.argsort(self.dates[idx], kind="stable")]
        return self._rows[k]

    def holdout_rows(self, h: int) -> np.ndarray:
        k = ("hold", h)
        if k not in self._rows:
            ok = self.eval_mask & np.isfinite(self.labels[h]) & (self.dates >= self.holdout_start)
            idx = np.flatnonzero(ok)
            self._rows[k] = idx[np.argsort(self.dates[idx], kind="stable")]
        return self._rows[k]

    def discovery_eval_rows(self) -> np.ndarray:
        """Union of discovery rows over horizons (for coverage/integrity checks)."""
        k = ("disc_any",)
        if k not in self._rows:
            ok = self.eval_mask & (self.dates < self.holdout_start - self.embargo_days)
            self._rows[k] = np.flatnonzero(ok)
        return self._rows[k]

    def fingerprint_hash(self) -> str:
        h = hashlib.sha256()
        h.update(self.name.encode())
        h.update(str(self.meta.get("data_version", "")).encode())
        h.update(np.ascontiguousarray(self.dates).tobytes())
        for k in sorted(self.labels):
            h.update(np.nan_to_num(self.labels[k], nan=-999).round(8).tobytes())
        for k in sorted(self.ctx.variables):
            h.update(k.encode())
            h.update(np.nan_to_num(self.ctx.variables[k], nan=-999).round(8).tobytes())
        return h.hexdigest()[:16]

    def with_labels(self, labels: dict[int, np.ndarray], resid: dict[int, np.ndarray] | None = None,
                    name: str | None = None) -> "Dataset":
        """Copy with replaced labels (null experiments). Variables are shared (read-only)."""
        d = Dataset(**{**{f: getattr(self, f) for f in self.__dataclass_fields__ if f not in ("_rows",)},
                       "labels": labels, "resid": resid if resid is not None else labels,
                       "name": name or self.name})
        d._rows = {}
        return d

    def with_variables(self, variables: dict[str, np.ndarray], name: str) -> "Dataset":
        ctx = EvalContext(self.ctx.n, variables, self.ctx.prev_idx, self.ctx.cs, self.ctx.sector,
                          self.ctx.size_bucket)
        d = Dataset(**{**{f: getattr(self, f) for f in self.__dataclass_fields__ if f not in ("_rows",)},
                       "ctx": ctx, "name": name})
        d._rows = {}
        return d


def month_residuals(y: np.ndarray, x: np.ndarray, month: np.ndarray, mask: np.ndarray, min_n: int = 8) -> np.ndarray:
    """Residual of y on x (OLS with intercept) within each month; NaN where not estimable."""
    out = np.full(len(y), np.nan)
    ok = mask & np.isfinite(y) & np.isfinite(x)
    for m in np.unique(month[ok]):
        r = np.flatnonzero(ok & (month == m))
        if len(r) < min_n or np.std(x[r]) == 0:
            out[r] = y[r] - y[r].mean() if len(r) >= 2 else np.nan
            continue
        b = np.polyfit(x[r], y[r], 1)
        out[r] = y[r] - np.polyval(b, x[r])
    return out


def day_number(ts) -> np.ndarray:
    return (pd.to_datetime(pd.Series(ts)).to_numpy().astype("datetime64[D]").astype(np.int64))
