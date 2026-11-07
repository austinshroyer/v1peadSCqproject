"""Evaluation context: the numerical substrate expressions are evaluated on.

An observation is one earnings event (row ``i``). Every variable is a float
array of length ``n`` whose value is known at that event's *decision time*
(the observable close, day0+1). Two structural helpers make time-series and
cross-sectional operators point-in-time safe by construction:

* ``prev_idx[k-1, i]`` – row index of the k-th PREVIOUS event of the same
  company (ordered by decision time), or -1. Time-series operators only ever
  look backwards through this table, so they can never read a later event.
* ``CrossSection`` – for each event, the trailing window of events whose
  decision date lies in ``(d - window_days, d]``. Cross-sectional operators
  rank / standardise an event only against events already decided at ``d``.
  Events decided on the same date are mutually visible (they are all known at
  that close), never later ones.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MAX_LAG = 12


@dataclass
class CrossSection:
    """Trailing calendar-window cross sections over a date-sorted order."""

    dates: np.ndarray  # int64 day numbers per row
    population: np.ndarray  # bool: rows that form the reference population (in-universe)
    window_days: int = 90
    min_obs: int = 10
    order: np.ndarray = field(init=False)
    blk_start: np.ndarray = field(init=False)
    blk_end: np.ndarray = field(init=False)
    win_start: np.ndarray = field(init=False)

    def __post_init__(self):
        self.order = np.argsort(self.dates, kind="stable")
        d = self.dates[self.order]
        starts = np.flatnonzero(np.r_[True, d[1:] != d[:-1]])
        self.blk_start = starts
        self.blk_end = np.r_[starts[1:], len(d)]
        self.win_start = np.searchsorted(d, d[starts] - self.window_days, side="right")

    # ------------------------------------------------------------------
    def _sub(self, rows: np.ndarray | None) -> "CrossSection":
        return self if rows is None else CrossSection(self.dates[rows], self.population[rows], self.window_days,
                                                      self.min_obs)

    def rank(self, x: np.ndarray) -> np.ndarray:
        """Percentile (0..1, mid-rank for ties) of each row within its trailing window."""
        out = np.full(len(x), np.nan)
        xs = x[self.order]
        pop = self.population[self.order] & np.isfinite(xs)
        for bs, be, ws in zip(self.blk_start, self.blk_end, self.win_start):
            wv = xs[ws:be][pop[ws:be]]
            if len(wv) < self.min_obs:
                continue
            srt = np.sort(wv)
            v = xs[bs:be]
            r = (np.searchsorted(srt, v, "left") + np.searchsorted(srt, v, "right")) / (2.0 * len(srt))
            out[self.order[bs:be]] = np.where(np.isfinite(v), r, np.nan)
        return out

    def moments(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Trailing-window mean, std and count of the population (vectorised with cumulative sums)."""
        xs = x[self.order]
        ok = self.population[self.order] & np.isfinite(xs)
        v = np.where(ok, xs, 0.0)
        c0 = np.r_[0, np.cumsum(ok)]
        c1 = np.r_[0.0, np.cumsum(v)]
        c2 = np.r_[0.0, np.cumsum(v * v)]
        cnt = np.empty(len(x))
        mu = np.empty(len(x))
        sd = np.empty(len(x))
        for bs, be, ws in zip(self.blk_start, self.blk_end, self.win_start):
            n = c0[be] - c0[ws]
            s1 = c1[be] - c1[ws]
            s2 = c2[be] - c2[ws]
            m = s1 / n if n else np.nan
            var = (s2 - n * m * m) / (n - 1) if n > 1 else np.nan
            cnt[bs:be], mu[bs:be], sd[bs:be] = n, m, np.sqrt(max(var, 0.0)) if np.isfinite(var) else np.nan
        out_c, out_m, out_s = (np.empty(len(x)) for _ in range(3))
        out_c[self.order], out_m[self.order], out_s[self.order] = cnt, mu, sd
        return out_m, out_s, out_c


@dataclass
class EvalContext:
    n: int
    variables: dict[str, np.ndarray]
    prev_idx: np.ndarray  # (MAX_LAG, n) int
    cs: CrossSection
    sector: np.ndarray  # int codes, -1 unknown
    size_bucket: np.ndarray  # int codes 0..2 (PIT trailing size tercile), -1 unknown
    _group_cs: dict = field(default_factory=dict)

    def var(self, name: str) -> np.ndarray:
        return self.variables[name]

    def group_cs(self, key: str) -> list[tuple[np.ndarray, CrossSection]]:
        """Cross-section helpers restricted to each sector / size bucket."""
        if key not in self._group_cs:
            codes = self.sector if key == "sector" else self.size_bucket
            groups = []
            for g in np.unique(codes[codes >= 0]):
                rows = np.flatnonzero(codes == g)
                groups.append((rows, self.cs._sub(rows)))
            self._group_cs[key] = groups
        return self._group_cs[key]

    def lag_matrix(self, x: np.ndarray, w: int) -> np.ndarray:
        """Rows: x_t, x_{t-1}, …, x_{t-w+1} (previous events of the same company; NaN when absent)."""
        w = int(min(max(w, 1), MAX_LAG + 1))
        m = np.empty((w, self.n))
        m[0] = x
        for k in range(1, w):
            idx = self.prev_idx[k - 1]
            m[k] = np.where(idx >= 0, x[np.maximum(idx, 0)], np.nan)
        return m


def build_prev_idx(entity: np.ndarray, order_key: np.ndarray, max_lag: int = MAX_LAG) -> np.ndarray:
    """prev_idx[k-1, i] = index of the k-th previous row of the same entity by ``order_key`` (−1 if none)."""
    n = len(entity)
    o = np.lexsort((order_key, entity))
    ent = entity[o]
    out = np.full((max_lag, n), -1, dtype=np.int64)
    for k in range(1, max_lag + 1):
        same = np.zeros(n, dtype=bool)
        same[k:] = ent[k:] == ent[:-k]
        prev = np.full(n, -1, dtype=np.int64)
        prev[k:] = o[:-k]
        out[k - 1, o] = np.where(same, prev, -1)
    return out
