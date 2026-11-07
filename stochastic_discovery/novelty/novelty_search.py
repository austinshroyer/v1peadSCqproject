"""Novelty search over behavioural fingerprints.

A fingerprint (27 dimensions, each squashed to roughly [-1, 1]) describes what
a signal DOES on the discovery period – its correlation with SUE / EAR / the
composite / size / volatility / momentum, its IC across horizons, size
terciles, volatility and trend regimes, its sector dispersion, the shape of its
quintile return profile and its distribution – not what its formula looks like.
Fingerprints are direction-normalised (a signal and its negative coincide).

novelty(c) = mean distance to the k nearest neighbours among the current
population, the novelty archive (all past runs) and the existing PEAD signals.
Distance metrics: euclidean (default), manhattan or cosine.
"""
from __future__ import annotations

import numpy as np


def pairwise(a: np.ndarray, b: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    if metric == "manhattan":
        return np.abs(a[:, None, :] - b[None, :, :]).sum(-1)
    if metric == "cosine":
        na = np.linalg.norm(a, axis=1, keepdims=True)
        nb = np.linalg.norm(b, axis=1, keepdims=True)
        return 1 - (a @ b.T) / np.maximum(na * nb.T, 1e-12)
    d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
    return np.sqrt(np.maximum(d2, 0))


def novelty_scores(fps: np.ndarray, reference: np.ndarray | None, k: int = 10, metric: str = "euclidean") -> np.ndarray:
    """kNN novelty of each row of ``fps`` against (other rows of fps) ∪ reference."""
    if len(fps) == 0:
        return np.zeros(0)
    ref = fps if reference is None or len(reference) == 0 else np.vstack([fps, reference])
    d = pairwise(fps, ref, metric)
    n = len(fps)
    d[np.arange(n), np.arange(n)] = np.inf  # exclude self
    kk = min(k, max(d.shape[1] - 1, 1))
    part = np.partition(d, kk - 1, axis=1)[:, :kk]
    part[~np.isfinite(part)] = np.nan
    out = np.nanmean(part, axis=1)
    return np.nan_to_num(out, nan=0.0)


def diversity(fps: np.ndarray, metric: str = "euclidean", max_n: int = 400) -> float:
    """Mean pairwise behavioural distance of a population (sub-sampled deterministically)."""
    if len(fps) < 2:
        return 0.0
    f = fps[:: max(1, len(fps) // max_n)]
    d = pairwise(f, f, metric)
    iu = np.triu_indices(len(f), 1)
    return float(np.mean(d[iu]))
