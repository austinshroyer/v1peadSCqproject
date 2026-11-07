"""Extensible, typed operator library.

Every operator declares its argument types, return type, integer/float
parameters with a bounded set of legal values, a vectorised implementation and
a human-readable format. Adding an operator = one ``register(Operator(...))``
call; the generator, mutation, crossover, simplifier, parser and evaluator pick
it up from the registry.

Types: ``num`` (float array) and ``bool`` (float array of 0/1/NaN).

Time-series operators run over a company's own sequence of earnings events
(units = events ≈ quarters), strictly backwards. Daily-frequency rolling
windows (20-day volatility, 60-day momentum, …) are *variables* with a window
parameter (see the variable registry), because the observation unit is the
earnings event. Cross-sectional operators use the trailing 90-day window of
in-universe events (see ``context.CrossSection``).

All outputs are sanitised: ±inf → NaN, and magnitudes are clipped to ±1e9.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.special import ndtri

from stochastic_discovery.expressions.context import EvalContext

NUM, BOOL = "num", "bool"
BIG = 1e9
EPS = 1e-12

WIN_EVENTS = (2, 3, 4, 6, 8, 12)
WIN_STAT = (4, 6, 8, 12)  # higher moments / correlations need ≥ 4 points
LAGS = (1, 2, 3, 4, 8)
POW = (0.5, 2.0, 3.0, 0.33)
MODS = (0.5, 1.0, 2.0, 5.0)
QUANT = (0.5, 0.7, 0.8, 0.9)


@dataclass
class Operator:
    name: str
    arg_types: tuple[str, ...]
    ret: str
    fn: Callable
    category: str
    fmt: str  # str.format template over {a}, {b}, {c} and params
    params: dict[str, tuple] = field(default_factory=dict)
    commutative: bool = False
    cost: float = 1.0  # relative compute weight (used by cost estimates)
    requires: tuple[str, ...] = ()  # variables that must exist in the dataset
    description: str = ""

    @property
    def arity(self) -> int:
        return len(self.arg_types)


REGISTRY: dict[str, Operator] = {}


def register(op: Operator) -> Operator:
    if op.name in REGISTRY:
        raise ValueError(f"operator {op.name} already registered")
    REGISTRY[op.name] = op
    return op


def clean(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = np.where(np.isfinite(x), x, np.nan)
    return np.clip(x, -BIG, BIG)


def _nanop(f, m, minp):
    cnt = np.sum(np.isfinite(m), axis=0)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            r = f(m, axis=0)
    return np.where(cnt >= minp, r, np.nan)


def _minp(w):
    return max(2, int(np.ceil(w / 2)))


# ---------------------------------------------------------------- arithmetic
def _div(c, a, p):
    num, den = a
    return np.where(np.abs(den) > EPS, num / np.where(np.abs(den) > EPS, den, 1.0), np.nan)


def _pow(c, a, p):
    x = np.clip(a[0], -1e3, 1e3)
    return np.sign(x) * np.abs(x) ** p["p"]


register(Operator("add", (NUM, NUM), NUM, lambda c, a, p: a[0] + a[1], "arithmetic", "({a} + {b})", commutative=True))
register(Operator("sub", (NUM, NUM), NUM, lambda c, a, p: a[0] - a[1], "arithmetic", "({a} − {b})"))
register(Operator("mul", (NUM, NUM), NUM, lambda c, a, p: a[0] * a[1], "arithmetic", "({a} × {b})", commutative=True))
register(Operator("div", (NUM, NUM), NUM, _div, "arithmetic", "({a} / {b})",
                  description="Safe division: |denominator| ≤ 1e-12 → missing."))
register(Operator("pow", (NUM,), NUM, _pow, "arithmetic", "spow({a}, {p})", {"p": POW},
                  description="Signed power sign(x)|x|^p with x bounded to ±1000."))
register(Operator("mod", (NUM,), NUM, lambda c, a, p: np.fmod(a[0], p["m"]), "arithmetic", "({a} mod {m})", {"m": MODS},
                  description="Remainder; meaningful for cyclic or count-like inputs."))
register(Operator("min2", (NUM, NUM), NUM, lambda c, a, p: np.fmin(a[0], a[1]), "arithmetic", "min({a}, {b})",
                  commutative=True))
register(Operator("max2", (NUM, NUM), NUM, lambda c, a, p: np.fmax(a[0], a[1]), "arithmetic", "max({a}, {b})",
                  commutative=True))

# ---------------------------------------------------------------- nonlinear
register(Operator("abs", (NUM,), NUM, lambda c, a, p: np.abs(a[0]), "nonlinear", "|{a}|"))
register(Operator("neg", (NUM,), NUM, lambda c, a, p: -a[0], "nonlinear", "−{a}"))
register(Operator("slog", (NUM,), NUM, lambda c, a, p: np.sign(a[0]) * np.log1p(np.abs(a[0])), "nonlinear",
                  "slog({a})", description="Signed log: sign(x)·ln(1+|x|) (defined everywhere)."))
register(Operator("ssqrt", (NUM,), NUM, lambda c, a, p: np.sign(a[0]) * np.sqrt(np.abs(a[0])), "nonlinear",
                  "ssqrt({a})", description="Signed square root."))
register(Operator("bexp", (NUM,), NUM, lambda c, a, p: np.exp(np.clip(a[0], -10, 10)), "nonlinear", "exp({a})",
                  description="Exponential with input clipped to ±10."))
register(Operator("sigmoid", (NUM,), NUM, lambda c, a, p: 1 / (1 + np.exp(-np.clip(a[0], -50, 50))), "nonlinear",
                  "σ({a})"))
register(Operator("tanh", (NUM,), NUM, lambda c, a, p: np.tanh(a[0]), "nonlinear", "tanh({a})"))
register(Operator("sign", (NUM,), NUM, lambda c, a, p: np.sign(a[0]), "nonlinear", "sign({a})"))
register(Operator("square", (NUM,), NUM, lambda c, a, p: np.clip(a[0], -1e4, 1e4) ** 2, "nonlinear", "({a})²"))
register(Operator("recip", (NUM,), NUM, lambda c, a, p: _div(c, (np.ones_like(a[0]), a[0]), p), "nonlinear",
                  "1/{a}", description="Safe reciprocal."))


# ---------------------------------------------------------------- time series (company event history)
def _lag(c, a, p):
    return c.lag_matrix(a[0], p["k"] + 1)[p["k"]]


def _diff(c, a, p):
    return a[0] - _lag(c, a, p)


def _pct(c, a, p):
    prev = _lag(c, a, p)
    return np.where(np.abs(prev) > EPS, a[0] / np.where(np.abs(prev) > EPS, np.abs(prev), 1.0) - np.sign(prev), np.nan)


def _ts(f):
    def fn(c, a, p):
        return _nanop(f, c.lag_matrix(a[0], p["w"]), _minp(p["w"]))
    return fn


def _ts_rank(c, a, p):
    m = c.lag_matrix(a[0], p["w"])
    ok = np.isfinite(m)
    cur = m[0]
    less = np.sum((m < cur) & ok, axis=0) + 0.5 * (np.sum((m == cur) & ok, axis=0) - 1)
    cnt = ok.sum(axis=0)
    return np.where((cnt >= _minp(p["w"])) & np.isfinite(cur), less / np.maximum(cnt - 1, 1), np.nan)


def _ts_z(c, a, p):
    m = c.lag_matrix(a[0], p["w"])
    mu = _nanop(np.nanmean, m, _minp(p["w"]))
    sd = _nanop(lambda x, axis: np.nanstd(x, axis=axis, ddof=1), m, _minp(p["w"]))
    return np.where(sd > EPS, (a[0] - mu) / np.where(sd > EPS, sd, 1.0), np.nan)


def _moment(k):
    def f(m, axis):
        mu = np.nanmean(m, axis=axis)
        d = m - mu
        sd = np.sqrt(np.nanmean(d * d, axis=axis))
        r = np.nanmean(d ** k, axis=axis) / np.where(sd > EPS, sd, np.nan) ** k
        return r - 3.0 if k == 4 else r
    return f


def _ts_pair(kind):
    def fn(c, a, p):
        w = p["w"]
        x, y = c.lag_matrix(a[0], w), c.lag_matrix(a[1], w)
        ok = np.isfinite(x) & np.isfinite(y)
        n = ok.sum(axis=0)
        xm = np.where(ok, x, 0).sum(0) / np.maximum(n, 1)
        ym = np.where(ok, y, 0).sum(0) / np.maximum(n, 1)
        dx, dy = np.where(ok, x - xm, 0), np.where(ok, y - ym, 0)
        cov = (dx * dy).sum(0) / np.maximum(n - 1, 1)
        if kind == "cov":
            r = cov
        else:
            sx = np.sqrt((dx * dx).sum(0) / np.maximum(n - 1, 1))
            sy = np.sqrt((dy * dy).sum(0) / np.maximum(n - 1, 1))
            r = np.where((sx > EPS) & (sy > EPS), cov / np.where((sx > EPS) & (sy > EPS), sx * sy, 1.0), np.nan)
        return np.where(n >= max(3, _minp(w)), r, np.nan)
    return fn


register(Operator("lag", (NUM,), NUM, _lag, "time_series", "lag({a}, {k})", {"k": LAGS},
                  description="Value at the company's k-th previous earnings event."))
register(Operator("diff", (NUM,), NUM, _diff, "time_series", "Δ{k}({a})", {"k": LAGS},
                  description="x − lag(x, k). Also serves as 'momentum' over k events."))
register(Operator("pct_change", (NUM,), NUM, _pct, "time_series", "%Δ{k}({a})", {"k": LAGS},
                  description="(x − lag)/|lag| (sign-safe rate of change)."))
register(Operator("ts_mean", (NUM,), NUM, _ts(np.nanmean), "statistical", "mean_{w}({a})", {"w": WIN_EVENTS}))
register(Operator("ts_std", (NUM,), NUM, _ts(lambda m, axis: np.nanstd(m, axis=axis, ddof=1)), "statistical",
                  "std_{w}({a})", {"w": WIN_EVENTS}))
register(Operator("ts_min", (NUM,), NUM, _ts(np.nanmin), "statistical", "min_{w}({a})", {"w": WIN_EVENTS}))
register(Operator("ts_max", (NUM,), NUM, _ts(np.nanmax), "statistical", "max_{w}({a})", {"w": WIN_EVENTS}))
register(Operator("ts_rank", (NUM,), NUM, _ts_rank, "statistical", "tsrank_{w}({a})", {"w": WIN_EVENTS},
                  description="Rank of the current value among the company's last w events (0..1)."))
register(Operator("ts_zscore", (NUM,), NUM, _ts_z, "statistical", "tsz_{w}({a})", {"w": WIN_EVENTS}))
register(Operator("ts_skew", (NUM,), NUM, _ts(_moment(3)), "statistical", "skew_{w}({a})", {"w": WIN_STAT}))
register(Operator("ts_kurt", (NUM,), NUM, _ts(_moment(4)), "statistical", "kurt_{w}({a})", {"w": WIN_STAT}))
register(Operator("ts_corr", (NUM, NUM), NUM, _ts_pair("corr"), "statistical", "corr_{w}({a}, {b})", {"w": WIN_STAT},
                  commutative=True))
register(Operator("ts_cov", (NUM, NUM), NUM, _ts_pair("cov"), "statistical", "cov_{w}({a}, {b})", {"w": WIN_STAT},
                  commutative=True))
register(Operator("ma_ratio", (NUM,), NUM,
                  lambda c, a, p: _div(c, (a[0], _ts(np.nanmean)(c, a, p)), p), "time_series", "{a}/mean_{w}({a})",
                  {"w": WIN_EVENTS}, description="Current value relative to its own moving average."))
register(Operator("ts_vol", (NUM,), NUM,
                  lambda c, a, p: _ts(lambda m, axis: np.nanstd(m, axis=axis, ddof=1))(c, (_diff(c, a, {"k": 1}),), p),
                  "time_series", "vol_{w}({a})", {"w": WIN_STAT}, description="Rolling std of first differences."))


# ---------------------------------------------------------------- cross-sectional (trailing 90 days, PIT)
def _cs_rank(c, a, p):
    return c.cs.rank(a[0])


def _cs_z(c, a, p):
    mu, sd, n = c.cs.moments(a[0])
    return np.clip(np.where((sd > EPS) & (n >= c.cs.min_obs), (a[0] - mu) / np.where(sd > EPS, sd, 1.0), np.nan), -5, 5)


def _cs_demean(c, a, p):
    mu, _, n = c.cs.moments(a[0])
    return np.where(n >= c.cs.min_obs, a[0] - mu, np.nan)


def _grp_rank(key):
    def fn(c, a, p):
        out = np.full(c.n, np.nan)
        for rows, cs in c.group_cs(key):
            out[rows] = cs.rank(a[0][rows])
        return out
    return fn


def _sector_demean(c, a, p):
    out = np.full(c.n, np.nan)
    for rows, cs in c.group_cs("sector"):
        mu, _, n = cs.moments(a[0][rows])
        out[rows] = np.where(n >= cs.min_obs, a[0][rows] - mu, np.nan)
    return out


register(Operator("cs_rank", (NUM,), NUM, _cs_rank, "cross_sectional", "rank({a})", cost=6,
                  description="Percentile among in-universe events decided in the trailing 90 days."))
register(Operator("cs_zscore", (NUM,), NUM, _cs_z, "cross_sectional", "z({a})", cost=2))
register(Operator("cs_gauss", (NUM,), NUM,
                  lambda c, a, p: ndtri(np.clip(_cs_rank(c, a, p), 0.005, 0.995)), "cross_sectional", "Φ⁻¹(rank({a}))",
                  cost=6, description="Rank mapped to a standard normal quantile (percentile transformation)."))
register(Operator("sector_rank", (NUM,), NUM, _grp_rank("sector"), "cross_sectional", "sector_rank({a})", cost=7,
                  description="Percentile within the same sector over the trailing window."))
register(Operator("size_rank", (NUM,), NUM, _grp_rank("size"), "cross_sectional", "size_rank({a})", cost=7,
                  description="Percentile within the same point-in-time market-cap tercile."))

# ---------------------------------------------------------------- conditional
register(Operator("gt", (NUM, NUM), BOOL, lambda c, a, p: np.where(np.isfinite(a[0]) & np.isfinite(a[1]),
                                                                   (a[0] > a[1]).astype(float), np.nan),
                  "conditional", "({a} > {b})"))
register(Operator("lt", (NUM, NUM), BOOL, lambda c, a, p: np.where(np.isfinite(a[0]) & np.isfinite(a[1]),
                                                                   (a[0] < a[1]).astype(float), np.nan),
                  "conditional", "({a} < {b})"))
register(Operator("and", (BOOL, BOOL), BOOL, lambda c, a, p: np.where(np.isfinite(a[0]) & np.isfinite(a[1]), ((a[0] > 0.5) & (a[1] > 0.5)).astype(float), np.nan),
                  "conditional", "({a} AND {b})", commutative=True))
register(Operator("or", (BOOL, BOOL), BOOL,
                  lambda c, a, p: np.where(np.isfinite(a[0]) & np.isfinite(a[1]),
                                           ((a[0] > 0.5) | (a[1] > 0.5)).astype(float), np.nan),
                  "conditional", "({a} OR {b})", commutative=True))
register(Operator("not", (BOOL,), BOOL, lambda c, a, p: np.where(np.isfinite(a[0]), 1.0 - (a[0] > 0.5), np.nan),
                  "conditional", "NOT {a}"))
register(Operator("ifelse", (BOOL, NUM, NUM), NUM,
                  lambda c, a, p: np.where(np.isfinite(a[0]), np.where(a[0] > 0.5, a[1], a[2]), np.nan),
                  "conditional", "if {a} then {b} else {c}"))
register(Operator("filter", (NUM, BOOL), NUM,
                  lambda c, a, p: np.where(np.isfinite(a[1]), np.where(a[1] > 0.5, a[0], 0.0), np.nan),
                  "conditional", "{a}·𝟙[{b}]", description="Keep x where the condition holds, else 0."))
register(Operator("cs_top", (NUM,), BOOL, lambda c, a, p: np.where(np.isfinite(r := _cs_rank(c, a, p)),
                                                                   (r > p["q"]).astype(float), np.nan),
                  "conditional", "(rank({a}) > {q})", {"q": QUANT}, cost=6,
                  description="Threshold filter: in the top (1−q) of the trailing cross-section."))
register(Operator("cs_bottom", (NUM,), BOOL, lambda c, a, p: np.where(np.isfinite(r := _cs_rank(c, a, p)),
                                                                      (r < 1 - p["q"]).astype(float), np.nan),
                  "conditional", "(rank({a}) < 1−{q})", {"q": QUANT}, cost=6))


# ---------------------------------------------------------------- financially meaningful
def _surprise(c, a, p):
    """(x − mean of the previous w events) / std of the previous w events – own-history surprise."""
    m = c.lag_matrix(a[0], p["w"] + 1)[1:]
    mu = _nanop(np.nanmean, m, _minp(p["w"]))
    sd = _nanop(lambda x, axis: np.nanstd(x, axis=axis, ddof=1), m, _minp(p["w"]))
    floor = np.maximum(np.abs(mu) * 1e-3, EPS)
    return np.clip(np.where(np.isfinite(sd), (a[0] - mu) / np.maximum(sd, floor), np.nan), -20, 20)


def _consistency(c, a, p):
    m = c.lag_matrix(a[0], p["w"])
    ok = np.isfinite(m)
    return np.where(ok.sum(0) >= _minp(p["w"]), np.where(ok, m > 0, False).sum(0) / np.maximum(ok.sum(0), 1), np.nan)


register(Operator("surprise", (NUM,), NUM, _surprise, "financial", "surprise_{w}({a})", {"w": (4, 6, 8, 12)},
                  description="Standardised surprise vs the company's own previous w events "
                              "(earnings- or volume-surprise normalisation)."))
register(Operator("consistency", (NUM,), NUM, _consistency, "financial", "consist_{w}({a})", {"w": (4, 6, 8, 12)},
                  description="Share of the last w events with a positive value (e.g. earnings consistency)."))
register(Operator("risk_adj", (NUM,), NUM, lambda c, a, p: _div(c, (a[0], c.var("vol_60d")), p), "financial",
                  "{a}/σ60", requires=("vol_60d",), description="Divide by 60-day daily return volatility."))
register(Operator("net_spread", (NUM,), NUM, lambda c, a, p: a[0] - np.nan_to_num(c.var("spread_20d"), nan=0.006),
                  "financial", "({a} − spread)", requires=("spread_20d",),
                  description="Liquidity-adjusted return: subtract the estimated bid-ask spread "
                              "(60 bps assumed when missing)."))
register(Operator("mkt_rel", (NUM,), NUM, _cs_demean, "financial", "({a} − mkt avg)", cost=2,
                  description="Market-relative: minus the trailing cross-sectional mean."))
register(Operator("sector_rel", (NUM,), NUM, _sector_demean, "financial", "({a} − sector avg)", cost=3,
                  description="Sector-relative: minus the trailing same-sector mean."))


def available_operators(enabled: list[str] | None, variables: set[str]) -> dict[str, Operator]:
    names = enabled if enabled else list(REGISTRY)
    return {k: REGISTRY[k] for k in names if k in REGISTRY and all(r in variables for r in REGISTRY[k].requires)}


def operator_table() -> list[dict]:
    return [{"operator": o.name, "category": o.category, "signature": f"({', '.join(o.arg_types)}) → {o.ret}",
             "params": ", ".join(f"{k}∈{list(v)}" for k, v in o.params.items()), "format": o.fmt,
             "description": o.description} for o in REGISTRY.values()]


def apply(op: Operator, ctx: EvalContext, args: list[np.ndarray], params: dict) -> np.ndarray:
    with np.errstate(all="ignore"):
        return clean(op.fn(ctx, args, params))
