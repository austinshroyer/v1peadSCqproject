"""NSGA-II machinery (Deb et al. 2002): non-dominated sorting, crowding distance, survivor selection.

All objectives are maximised. Fitness components stay separate and
inspectable – nothing is collapsed into an arbitrary weighted score. A rank-0
(Pareto-front) position is a statement about trade-offs on the discovery
period, never evidence of statistical validity.
"""
from __future__ import annotations

import numpy as np


def dominates_matrix(F: np.ndarray) -> np.ndarray:
    """D[i, j] = True if i dominates j (≥ on all, > on at least one)."""
    ge = (F[:, None, :] >= F[None, :, :]).all(-1)
    gt = (F[:, None, :] > F[None, :, :]).any(-1)
    return ge & gt


def non_dominated_sort(F: np.ndarray) -> np.ndarray:
    n = len(F)
    rank = np.full(n, -1)
    if n == 0:
        return rank
    D = dominates_matrix(F)
    dom_count = D.sum(0)  # how many dominate j
    current = np.flatnonzero(dom_count == 0)
    r = 0
    remaining = dom_count.copy()
    while len(current):
        rank[current] = r
        remaining = remaining - D[current].sum(0)
        remaining[rank >= 0] = -1
        current = np.flatnonzero(remaining == 0)
        r += 1
    return rank


def crowding_distance(F: np.ndarray) -> np.ndarray:
    n, m = F.shape
    if n <= 2:
        return np.full(n, np.inf)
    cd = np.zeros(n)
    for j in range(m):
        o = np.argsort(F[:, j], kind="stable")
        f = F[o, j]
        span = f[-1] - f[0]
        cd[o[0]] = cd[o[-1]] = np.inf
        if span > 0:
            cd[o[1:-1]] += (f[2:] - f[:-2]) / span
    return cd


def nsga2_select(F: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k survivors (front by front, last front by crowding distance)."""
    F = np.where(np.isfinite(F), F, -1e9)
    rank = non_dominated_sort(F)
    chosen: list[int] = []
    for r in range(rank.max() + 1 if len(rank) else 0):
        front = np.flatnonzero(rank == r)
        if len(chosen) + len(front) <= k:
            chosen.extend(front.tolist())
        else:
            cd = crowding_distance(F[front])
            order = front[np.argsort(-cd, kind="stable")]
            chosen.extend(order[: k - len(chosen)].tolist())
            break
    return np.array(chosen, dtype=int)


def rank_and_crowding(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    F = np.where(np.isfinite(F), F, -1e9)
    rank = non_dominated_sort(F)
    cd = np.zeros(len(F))
    for r in np.unique(rank):
        idx = np.flatnonzero(rank == r)
        cd[idx] = crowding_distance(F[idx])
    return rank, cd
