"""Parent selection and survivor selection.

Parent selection (configurable):

* ``tournament``         – NSGA-II crowded-comparison tournament (lower Pareto
                           rank wins, ties → larger crowding distance)
* ``novelty_tournament`` – tournament on novelty only
* ``random``             – uniform

Survivor selection ((μ+λ), elitist): a ``novelty_weight`` share of the next
population is filled by pure novelty ranking (novelty-search slots), the rest
by NSGA-II over the enabled objectives. Elites therefore survive, but a
reserved share of slots always goes to the behaviourally most unusual
candidates, which keeps the population from converging on one formula family.
"""
from __future__ import annotations

import numpy as np

from stochastic_discovery.fitness.pareto import nsga2_select, rank_and_crowding


def tournament(rng: np.random.Generator, rank: np.ndarray, crowd: np.ndarray, k: int) -> int:
    cand = rng.choice(len(rank), size=min(k, len(rank)), replace=False)
    best = cand[0]
    for c in cand[1:]:
        if rank[c] < rank[best] or (rank[c] == rank[best] and crowd[c] > crowd[best]):
            best = c
    return int(best)


def novelty_tournament(rng: np.random.Generator, novelty: np.ndarray, k: int) -> int:
    cand = rng.choice(len(novelty), size=min(k, len(novelty)), replace=False)
    return int(cand[np.argmax(novelty[cand])])


def make_parent_selector(method: str, F: np.ndarray, novelty: np.ndarray, k: int):
    rank, crowd = rank_and_crowding(F)

    def select(rng: np.random.Generator) -> int:
        if method == "novelty_tournament":
            return novelty_tournament(rng, novelty, k)
        if method == "random":
            return int(rng.integers(len(F)))
        return tournament(rng, rank, crowd, k)
    return select, rank, crowd


def survivors(F: np.ndarray, novelty: np.ndarray, valid: np.ndarray, n: int, novelty_weight: float) -> np.ndarray:
    """Indices of the next population."""
    idx_valid = np.flatnonzero(valid)
    if len(idx_valid) <= n:
        rest = np.flatnonzero(~valid)[: n - len(idx_valid)]
        return np.concatenate([idx_valid, rest]).astype(int)
    n_nov = int(round(novelty_weight * n))
    chosen: list[int] = []
    if n_nov:
        order = idx_valid[np.argsort(-novelty[idx_valid], kind="stable")]
        chosen = order[:n_nov].tolist()
    remaining = np.array([i for i in idx_valid if i not in set(chosen)], dtype=int)
    pick = remaining[nsga2_select(F[remaining], n - len(chosen))]
    return np.array(chosen + pick.tolist(), dtype=int)
