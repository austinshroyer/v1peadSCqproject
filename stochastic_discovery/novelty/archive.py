"""Novelty archive + MAP-Elites niche grid.

* **Novelty archive** (Lehman & Stanley): a candidate whose novelty exceeds an
  adaptive threshold is archived permanently – regardless of performance. The
  threshold rises when many candidates enter and decays when none do.
* **MAP-Elites** (Mouret & Clune): the behaviour space is cut into niches by
  five descriptors (3×3×3×3×3 = 243 cells):

    SUE dependence      |corr with SUE|  < .2 | .2–.5 | ≥ .5
    volatility tilt     corr with vol60  < −.15 | neutral | > .15
    size profile        strongest IC in small | mid | large caps
    horizon profile     best IC at 5–10 | 20 | 40–60 sessions
    regime dependence   IC(high vol) − IC(low vol) < −.03 | ≈ | > .03

  Each cell keeps its best candidate by quality (OOS IC t-stat, ties → simpler).
  A displaced elite is never deleted – it keeps its archive row and a
  ``displaced`` event is logged.

Being archived means "behaves unusually", never "works".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

NICHE_LABELS = (
    ("SUE-independent", "SUE-moderate", "SUE-dependent"),
    ("low-vol tilt", "vol-neutral", "high-vol tilt"),
    ("small-cap", "mid-cap", "large-cap"),
    ("short horizon", "20-day", "long horizon"),
    ("calm-regime", "regime-neutral", "volatile-regime"),
)


def niche_label(n: tuple) -> str:
    return " · ".join(NICHE_LABELS[i][v] for i, v in enumerate(n))


def niche_key(n: tuple) -> str:
    return "".join(str(int(v)) for v in n)


@dataclass
class ArchiveEntry:
    candidate_id: str
    fingerprint: np.ndarray
    quality: float
    novelty: float
    complexity: float
    niche: str
    kind: str  # "novelty" | "map_elites"


@dataclass
class NoveltyArchive:
    threshold: float = 0.6
    max_add_per_gen: int = 10
    entries: list[ArchiveEntry] = field(default_factory=list)
    elites: dict[str, ArchiveEntry] = field(default_factory=dict)

    def fingerprints(self) -> np.ndarray:
        fps = [e.fingerprint for e in self.entries] + [e.fingerprint for e in self.elites.values()]
        return np.array(fps) if fps else np.zeros((0, 0))

    def consider(self, cands: list[tuple[str, np.ndarray, float, float, float, tuple]]) -> tuple[list, list, list]:
        """cands: (id, fp, novelty, quality, complexity, niche). Returns (novelty adds, elite adds, displaced ids)."""
        added, elite_added, displaced = [], [], []
        order = sorted(cands, key=lambda c: -c[2])
        for cid, fp, nov, q, cx, ni in order:
            if len(added) < self.max_add_per_gen and nov >= self.threshold:
                e = ArchiveEntry(cid, fp, q, nov, cx, niche_key(ni), "novelty")
                self.entries.append(e)
                added.append(e)
        # adaptive threshold
        if len(added) >= self.max_add_per_gen:
            self.threshold *= 1.1
        elif not added:
            self.threshold *= 0.95
        for cid, fp, nov, q, cx, ni in cands:
            k = niche_key(ni)
            cur = self.elites.get(k)
            better = cur is None or q > cur.quality + 1e-9 or (abs(q - cur.quality) <= 1e-9 and cx < cur.complexity)
            if better and np.isfinite(q):
                if cur is not None:
                    displaced.append((cur.candidate_id, cid, k))
                e = ArchiveEntry(cid, fp, q, nov, cx, k, "map_elites")
                self.elites[k] = e
                elite_added.append(e)
        return added, elite_added, displaced

    def coverage(self) -> float:
        return len(self.elites) / 243.0
