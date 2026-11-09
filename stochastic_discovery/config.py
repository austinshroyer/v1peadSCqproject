"""Discovery configuration and the three operating modes."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields

from stochastic_discovery.evaluation.candidate_evaluator import OBJECTIVES

MODES = ("exploratory", "evolutionary", "validation")


@dataclass
class DiscoveryConfig:
    mode: str = "evolutionary"
    population_size: int = 120
    generations: int = 15
    mutation_rate: float = 0.6
    crossover_rate: float = 0.6
    selection_method: str = "tournament"  # tournament | novelty_tournament | random
    tournament_size: int = 3
    init_method: str = "ramped"  # ramped | full | grow
    init_max_depth: int = 4
    max_depth: int = 6
    max_nodes: int = 30
    variables: list[str] | None = None  # None = all available
    operators: list[str] | None = None  # None = all registered
    horizons: tuple[int, ...] = (5, 10, 20, 40, 60)
    objectives: tuple[str, ...] = OBJECTIVES
    novelty_weight: float = 0.25  # share of survivor slots filled by pure novelty ranking
    novelty_k: int = 10
    distance_metric: str = "euclidean"
    novelty_threshold: float = 0.6
    immigrant_rate: float = 0.1
    elite_count: int = 5  # always keep the best OOS-IC candidates
    seed_from_archive: bool = False
    n_seed_from_archive: int = 20
    max_evaluations: int | None = None
    max_minutes: float | None = None
    seed: int = 42
    n_workers: int = 1
    batch_size: int = 64
    k_folds: int = 4
    min_coverage: float = 0.5
    interesting_t: float = 2.0
    mutation_weights: dict = field(default_factory=dict)
    # optional validation-guided elitism (slow): every `vs_every` generations, run validation stages 1–8 on
    # the top `vs_candidates` candidates by OOS t ("semi-elites") and carry the `vs_elites` best validation
    # scores forward as the generation's elites (instead of the best OOS t). Stages run on discovery data only;
    # the holdout is never touched. Candidates chosen this way have been selected on validation, so their later
    # formal validation is biased upward – the one-shot holdout is the unbiased test for them.
    validation_selection: bool = False
    vs_candidates: int = 10
    vs_elites: int = 3
    vs_every: int = 1
    vs_backtests: bool = False  # include the backtest parts of cost stress / DSR (much slower; real runs only)
    vs_permutations: int = 100

    def validate(self) -> list[str]:
        e = []
        if self.mode not in MODES:
            e.append(f"mode must be one of {MODES}")
        if not 4 <= self.population_size <= 5000:
            e.append("population_size must be in [4, 5000]")
        if not 0 <= self.generations <= 1000:
            e.append("generations must be in [0, 1000]")
        for k in ("mutation_rate", "crossover_rate", "novelty_weight", "immigrant_rate"):
            if not 0 <= getattr(self, k) <= 1:
                e.append(f"{k} must be in [0, 1]")
        if not 2 <= self.max_depth <= 10:
            e.append("max_depth must be in [2, 10]")
        if not 3 <= self.max_nodes <= 80:
            e.append("max_nodes must be in [3, 80]")
        if self.init_max_depth > self.max_depth:
            e.append("init_max_depth must be ≤ max_depth")
        if not set(self.objectives) <= set(OBJECTIVES) or not self.objectives:
            e.append(f"objectives must be a non-empty subset of {OBJECTIVES}")
        if "predictive" not in self.objectives:
            e.append("'predictive' must remain an objective")
        if self.selection_method not in ("tournament", "novelty_tournament", "random"):
            e.append("unknown selection_method")
        if not set(self.horizons) <= {5, 10, 20, 40, 60} or not self.horizons:
            e.append("horizons must be a subset of 5/10/20/40/60")
        if self.validation_selection:
            if not 1 <= self.vs_candidates <= 200:
                e.append("vs_candidates must be in [1, 200]")
            if not 1 <= self.vs_elites <= self.vs_candidates:
                e.append("vs_elites must be between 1 and vs_candidates")
            if self.vs_elites > self.population_size:
                e.append("vs_elites must not exceed population_size")
            if self.vs_every < 1:
                e.append("vs_every must be ≥ 1")
            if not 20 <= self.vs_permutations <= 1000:
                e.append("vs_permutations must be in [20, 1000]")
        return e

    def to_json(self) -> str:
        d = asdict(self)
        d["horizons"] = list(self.horizons)
        d["objectives"] = list(self.objectives)
        return json.dumps(d, sort_keys=True)

    @staticmethod
    def from_json(s: str) -> "DiscoveryConfig":
        d = json.loads(s)
        names = {f.name for f in fields(DiscoveryConfig)}
        d = {k: v for k, v in d.items() if k in names}
        for k in ("horizons", "objectives"):
            if k in d:
                d[k] = tuple(d[k])
        return DiscoveryConfig(**d)


def mode_preset(mode: str, **overrides) -> DiscoveryConfig:
    """Sensible defaults per operating mode (all overridable)."""
    if mode == "exploratory":
        base = dict(mode=mode, population_size=150, generations=6, mutation_rate=0.9, crossover_rate=0.3,
                    novelty_weight=0.5, immigrant_rate=0.3, init_max_depth=5, selection_method="novelty_tournament",
                    elite_count=3)
    elif mode == "evolutionary":
        base = dict(mode=mode, population_size=120, generations=15, mutation_rate=0.6, crossover_rate=0.6,
                    novelty_weight=0.2, immigrant_rate=0.05, seed_from_archive=True)
    elif mode == "validation":
        base = dict(mode=mode, population_size=4, generations=0)
    else:
        raise ValueError(mode)
    base.update(overrides)
    return DiscoveryConfig(**base)
