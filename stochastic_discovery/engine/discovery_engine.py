"""The evolutionary discovery loop.

    initialise (ramped half-and-half random trees [+ archive seeds])
    evaluate → novelty vs (population ∪ archive ∪ PEAD reference signals)
    repeat for G generations:
        parents   ← tournament (Pareto rank / crowding, or novelty)
        offspring ← subtree crossover (p_c) and typed mutation (p_m), simplified,
                    structurally de-duplicated (rank-equivalence key)
        immigrants← fresh random trees (keeps diversity up)
        evaluate offspring (behaviourally de-duplicated by signal hash)
        survivors ← novelty slots + NSGA-II over the enabled objectives (+ forced elites)
        [optional] validation-guided elitism: the top ``vs_candidates`` by OOS t go
                    through validation stages 1–8 (discovery data only) and the
                    ``vs_elites`` best validation scores become the forced elites
        archive   ← novelty archive + MAP-Elites update (never deletes)
        persist generation, check pause / resume / terminate / budget

Determinism: every random draw comes from one ``numpy.random.Generator``
seeded by ``config.seed``; evaluation is deterministic, and parallel results
are consumed in submission order – so a run is reproducible from (seed,
dataset hash, config, archive state at start). Seed candidates loaded from the
archive are recorded in the run's ``estimate_json``/events.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from stochastic_discovery.config import DiscoveryConfig
from stochastic_discovery.engine.parallel import BatchEvaluator
from stochastic_discovery.engine.selection import make_parent_selector, survivors
from stochastic_discovery.engine.variation import crossover, mutate
from stochastic_discovery.evaluation.candidate_evaluator import EvalResult, EvalSettings, evaluate_candidate
from stochastic_discovery.expressions.expression_tree import Expression
from stochastic_discovery.expressions.grammar import Grammar
from stochastic_discovery.expressions.operators import available_operators
from stochastic_discovery.expressions.parser import parse_expression
from stochastic_discovery.expressions.simplifier import rank_key, simplify
from stochastic_discovery.fitness.pareto import rank_and_crowding
from stochastic_discovery.integration.dataset import Dataset
from stochastic_discovery.integration.variable_registry import families
from stochastic_discovery.novelty.archive import ArchiveEntry, NoveltyArchive, niche_key, niche_label
from stochastic_discovery.novelty.novelty_search import diversity, novelty_scores

REFERENCE_SIGNALS = {
    "SUE": "sue@60", "EAR": "ear@60", "PEAD composite": "(add (cs_zscore ear) (cs_zscore sue))@60",
    "SUE × size": "(mul log_mcap sue)@60", "SUE × volatility": "(mul sue vol_60d)@60",
    "announcement volume": "rel_volume@60", "momentum": "ret_120d@60",
}


@dataclass
class Candidate:
    cid: str
    expr: Expression
    generation: int
    origin: str
    parents: tuple = ()
    detail: str = ""
    result: EvalResult | None = None
    novelty: float = 0.0
    status: str = "generated"
    duplicate_of: str | None = None
    new_trial: bool = False

    @property
    def valid(self) -> bool:
        return bool(self.result and self.result.valid and self.result.fingerprint is not None)


@dataclass
class RunSummary:
    run_id: str
    status: str
    generations_done: int
    n_evaluated: int
    n_new_trials: int
    n_duplicates: int
    best: list[dict] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)
    archive_size: int = 0
    elite_cells: int = 0
    seconds: float = 0.0
    all_predictive: list[float] = field(default_factory=list)  # every scored (non-duplicate) candidate
    parsimonious: dict | None = None  # simplest candidate within 0.5 t-units of the best


def build_grammar(ds: Dataset, cfg: DiscoveryConfig) -> Grammar:
    names = [v for v in (cfg.variables or list(ds.var_types)) if v in ds.var_types]
    vt = {v: ds.var_types[v] for v in names}
    ops = available_operators(cfg.operators, set(ds.ctx.variables))
    return Grammar(vt, {v: ds.var_category.get(v, "other") for v in names}, ops, max_depth=cfg.max_depth,
                   max_nodes=cfg.max_nodes, init_max_depth=cfg.init_max_depth, horizons=tuple(cfg.horizons),
                   families={k: [x for x in v if x in vt] for k, v in families(names).items()})


class DiscoveryEngine:
    def __init__(self, ds: Dataset, cfg: DiscoveryConfig, db_path: Path | None = None, run_id: str | None = None,
                 progress=None, is_null: bool = False, null_kind: str | None = None, use_db_archive: bool = True,
                 strategy_cfg=None):
        errs = cfg.validate()
        if errs:
            raise ValueError("; ".join(errs))
        self.ds, self.cfg, self.db = ds, cfg, db_path
        self.run_id = run_id or f"sade_{time.strftime('%Y%m%d%H%M%S')}_{os.urandom(2).hex()}"
        self.progress = progress
        self.is_null, self.null_kind = is_null, null_kind
        self.rng = np.random.default_rng(cfg.seed)
        self.g = build_grammar(ds, cfg)
        self.st = EvalSettings(k_folds=cfg.k_folds, min_coverage=cfg.min_coverage)
        self.archive = NoveltyArchive(threshold=cfg.novelty_threshold)
        self.seen_keys: set[str] = set()
        self.hash_owner: dict[str, Candidate] = {}
        self.prior: dict[str, dict] = {}
        self.ref_fps = np.zeros((0, 0))
        self.counter = 0
        self.n_evaluated = self.n_new_trials = self.n_duplicates = 0
        self.eval_seconds = 0.0
        self.history: list[dict] = []
        self.all: dict[str, Candidate] = {}
        self.use_db_archive = use_db_archive and db_path is not None and not is_null
        self._pending_events: list[dict] = []
        self.strategy_cfg = strategy_cfg
        self.vs_cache: dict[str, dict] = {}  # candidate_id → in-loop validation result (deterministic)
        self.vs_family: np.ndarray = np.zeros(0)
        self.vs_nulls: list[float] = []
        self.vs_trials_base = 0
        self.n_loop_validations = 0

    # ------------------------------------------------------------------ helpers
    def _new_id(self, gen: int) -> str:
        self.counter += 1
        return f"{self.run_id}-g{gen:03d}-{self.counter:05d}"

    def _emit(self, msg: str, frac: float) -> None:
        if self.progress:
            self.progress(msg, frac)

    def _reference_fingerprints(self) -> np.ndarray:
        fps = []
        for s in REFERENCE_SIGNALS.values():
            try:
                e = parse_expression(s)
            except Exception:
                continue
            if not e.root.variables() <= set(self.ds.ctx.variables) or e.horizon not in self.ds.labels:
                continue
            r = evaluate_candidate(e, self.ds, None, self.st)
            if r.valid and r.fingerprint is not None:
                fps.append(r.fingerprint)
        return np.array(fps) if fps else np.zeros((0, 0))

    def _load_db_state(self) -> list[Expression]:
        """Archive fingerprints of previous real runs (for novelty) and optional seeds."""
        from stochastic_discovery.registry import store
        dh = self.ds.meta.get("dataset_hash", "")
        self.prior = store.load_prior_scored(self.db, dh)
        arch = store.load_archive(self.db, dh)
        seeds: list[Expression] = []
        if not arch.empty:
            for r in arch.drop_duplicates("candidate_id").to_dict("records"):
                fp = np.array(json.loads(r["fingerprint_json"]), dtype=float)
                self.archive.entries.append(ArchiveEntry(r["candidate_id"], fp, r["quality"] or 0, r["novelty"] or 0,
                                                         r["complexity"] or 0, r["niche"], "prior"))
            if self.cfg.seed_from_archive:
                top = arch.sort_values("quality", ascending=False).drop_duplicates("candidate_id")
                for s, h in zip(top["sexpr"].head(self.cfg.n_seed_from_archive), top["horizon"]):
                    try:
                        e = parse_expression(s, int(h))
                        if self.g.validate(e)[0]:
                            seeds.append(e)
                    except Exception:
                        continue
            # MAP-Elites: current elite per niche from prior runs
            el = arch[arch["archive_type"] == "map_elites"].sort_values("inserted_at")
            for r in el.to_dict("records"):
                cur = self.archive.elites.get(r["niche"])
                if cur is None or (r["quality"] or -99) > cur.quality:
                    self.archive.elites[r["niche"]] = ArchiveEntry(r["candidate_id"], np.array(
                        json.loads(r["fingerprint_json"])), r["quality"] or -99, r["novelty"] or 0,
                        r["complexity"] or 0, r["niche"], "map_elites")
        return seeds

    def _unique(self, e: Expression) -> bool:
        k = rank_key(e)
        if k in self.seen_keys:
            return False
        self.seen_keys.add(k)
        return True

    def _random_unique(self, gen: int, origin: str, max_tries: int = 200) -> Candidate | None:
        for _ in range(max_tries):
            e = simplify(self.g.random_expression(self.rng, self.cfg.init_method))
            if self.g.validate(e)[0] and self._unique(e):
                return Candidate(self._new_id(gen), e, gen, origin)
        return None

    # ------------------------------------------------------------------ evaluation
    def _evaluate(self, cands: list[Candidate], evaluator: BatchEvaluator) -> None:
        t0 = time.perf_counter()
        known = set(self.hash_owner) | set(self.prior)
        results: list[EvalResult] = []
        bs = max(1, self.cfg.batch_size)
        for i in range(0, len(cands), bs):
            results.extend(evaluator.run([c.expr for c in cands[i:i + bs]], known))
        for c, r in zip(cands, results):
            c.result = r
            self.n_evaluated += 1
            if not r.valid:
                c.status = "retired"
                continue
            h = r.signal_hash
            if h in self.hash_owner:
                own = self.hash_owner[h]
                c.duplicate_of = own.cid
                c.result = EvalResult(True, "", h, r.coverage, dict(own.result.objectives), dict(own.result.metrics),
                                      own.result.fingerprint, own.result.niche, r.eval_seconds)
                self.n_duplicates += 1
                c.status = "retired"
                continue
            if h in self.prior:
                p = self.prior[h]
                c.duplicate_of = p["candidate_id"]
                c.result = EvalResult(True, "", h, r.coverage,
                                      {k: p[k] for k in ("predictive", "stability", "simplicity", "independence")},
                                      {"oos_ic": p["oos_ic"], "oos_ic_t": p["oos_ic_t"], "ic_insample": p["ic_insample"],
                                       "incremental_oos_ic": p["incremental_oos_ic"],
                                       "net_top_quintile": p["net_top_quintile"]},
                                      np.array(json.loads(p["fingerprint_json"])), tuple(int(x) for x in p["niche"]),
                                      r.eval_seconds)
                self.n_duplicates += 1
                c.status = "retired"
                continue
            if r.fingerprint is None:  # valid signal not scored (should not happen)
                c.status = "retired"
                continue
            self.hash_owner[h] = c
            c.new_trial = True
            self.n_new_trials += 1
            c.status = "evaluated"
        self.eval_seconds += time.perf_counter() - t0

    def _objective_matrix(self, cands: list[Candidate]) -> np.ndarray:
        F = np.full((len(cands), len(self.cfg.objectives)), -1e9)
        for i, c in enumerate(cands):
            if c.valid and c.duplicate_of is None:
                for j, o in enumerate(self.cfg.objectives):
                    F[i, j] = c.novelty if o == "novelty" else c.result.objectives.get(o, -1e9)
        return F

    def _update_novelty(self, cands: list[Candidate]) -> None:
        live = [c for c in cands if c.valid]
        if not live:
            return
        fps = np.array([c.result.fingerprint for c in live])
        ref = [x for x in (self.archive.fingerprints(), self.ref_fps) if x.size]
        refm = np.vstack(ref) if ref else None
        nov = novelty_scores(fps, refm, self.cfg.novelty_k, self.cfg.distance_metric)
        for c, v in zip(live, nov):
            c.novelty = float(v)

    # ------------------------------------------------------------------ validation-guided elitism
    def _vs_setup(self) -> None:
        """Search family, null maxima and trial count from the database, loaded once per run."""
        if self.db is None:
            return
        from stochastic_discovery.registry import store
        if not self.is_null:
            self.vs_family = store.q(self.db, """SELECT predictive FROM candidate_signals WHERE valid
                                                 AND duplicate_of IS NULL AND NOT is_null""")["predictive"].to_numpy(float)
            self.vs_trials_base = store.trial_counts(self.db)["total"]
        nulls = store.q(self.db, "SELECT summary_json FROM null_experiments WHERE kind <> 'synthetic_planted'")
        self.vs_nulls = [m for m in (json.loads(s).get("max_predictive") for s in nulls["summary_json"])
                         if m is not None and np.isfinite(m)]

    def _validation_elites(self, gen: int, combined: list[Candidate], valid: np.ndarray, stats: dict) -> list[int]:
        """Validate the top semi-elites by OOS t; return indices of the best validation scores."""
        from stochastic_discovery.validation.pipeline import REQUIRED, validate, validation_score
        cfg = self.cfg
        semi = sorted([i for i in range(len(combined)) if valid[i]],
                      key=lambda i: -combined[i].result.objectives["predictive"])[: cfg.vs_candidates]
        own = np.array([c.result.objectives["predictive"] for c in self.hash_owner.values()], dtype=float)
        fam = np.concatenate([self.vs_family, own])
        n_trials = max(self.vs_trials_base + self.n_new_trials, 1)
        use_bt = cfg.vs_backtests and self.db is not None and not self.is_null
        scores = {}
        for j, i in enumerate(semi):
            c = combined[i]
            if c.cid not in self.vs_cache:
                self._emit(f"generation {gen}: validating semi-elite {j + 1}/{len(semi)}",
                           gen / max(cfg.generations, 1))
                try:
                    stg = validate(self.ds, c.expr, family_t=fam[np.isfinite(fam)], n_trials=n_trials,
                                   null_maxima=self.vs_nulls, min_null_runs=0, db=self.db if use_bt else None,
                                   strategy_cfg=self.strategy_cfg, n_perm=cfg.vs_permutations, seed=cfg.seed,
                                   persist_backtests=False)
                    sc = validation_score(stg)
                    failed = [k for k in REQUIRED if not stg.get(k, {}).get("passed")]
                except Exception as e:  # a failing validation must not kill the run
                    sc, failed = -1.0, [f"error: {type(e).__name__}: {e}"[:200]]
                self.vs_cache[c.cid] = {"score": sc, "failed": failed, "generation": gen}
                self.n_loop_validations += 1
                self._pending_events.append({"candidate_id": c.cid, "kind": "loop_validation",
                                             "payload_json": json.dumps({"generation": gen, "score": sc,
                                                                         "stages_passed": int(max(sc, 0)),
                                                                         "failed": failed, "backtests": use_bt})})
            scores[i] = self.vs_cache[c.cid]["score"]
        chosen = sorted(scores, key=lambda i: (-scores[i], -combined[i].result.objectives["predictive"]))
        chosen = chosen[: cfg.vs_elites]
        stats.update({"validated": len(semi), "validation_elites": [combined[i].cid for i in chosen],
                      "best_validation_score": max(scores.values()) if scores else None})
        return chosen

    def _is_interesting(self, c: Candidate) -> bool:
        m = c.result.metrics
        o = c.result.objectives
        return bool(c.valid and c.duplicate_of is None and o.get("predictive", -9) >= self.cfg.interesting_t
                    and (m.get("net_top_quintile") or -1) > 0 and o.get("stability", 0) >= 0.6
                    and (m.get("incremental_oos_ic") or -1) > 0)

    # ------------------------------------------------------------------ persistence
    def _persist(self, gen: int, new: list[Candidate], pop: list[Candidate], gen_row: dict, archive_rows: list[dict],
                 rank_updates: dict) -> None:
        if self.db is None:
            return
        from stochastic_discovery.registry import store
        ts = store.now()
        dh = self.ds.meta.get("dataset_hash", "")
        rows, trees, evals, fps, muts, xos, evs = [], [], [], [], [], [], []
        for c in new:
            r = c.result
            o = r.objectives if r else {}
            m = r.metrics if r else {}
            summ = c.expr.summary()
            rows.append({
                "candidate_id": c.cid, "run_id": self.run_id, "generation": c.generation, "origin": c.origin,
                "expr_hash": c.expr.hash(), "rank_key": rank_key(c.expr), "signal_hash": r.signal_hash if r else None,
                "sexpr": c.expr.sexpr(), "formula": c.expr.formula(), "horizon": c.expr.horizon,
                "variables": ",".join(sorted(c.expr.root.variables())), "operations": ",".join(c.expr.root.operators()),
                "n_nodes": summ["n_nodes"], "depth": summ["depth"], "complexity": summ["complexity"],
                "valid": bool(r and r.valid), "invalid_reason": (r.reason if r and not r.valid else None),
                "duplicate_of": c.duplicate_of, "predictive": o.get("predictive"), "novelty": c.novelty if c.valid else None,
                "stability": o.get("stability"), "simplicity": o.get("simplicity"), "independence": o.get("independence"),
                "oos_ic": m.get("oos_ic"), "oos_ic_t": m.get("oos_ic_t"), "ic_insample": m.get("ic_insample"),
                "incremental_oos_ic": m.get("incremental_oos_ic"), "net_top_quintile": m.get("net_top_quintile"),
                "coverage": r.coverage if r else None, "niche": niche_key(r.niche) if r and r.niche else None,
                "status": c.status,
                "retirement_reason": (f"failed integrity checks: {r.reason}" if r and not r.valid else
                                      (f"duplicate of {c.duplicate_of}" if c.duplicate_of else None)),
                "is_null": self.is_null, "random_seed": self.cfg.seed, "eval_seconds": r.eval_seconds if r else None,
                "created_at": ts})
            trees.append({"candidate_id": c.cid, "expr_hash": c.expr.hash(), "sexpr": c.expr.sexpr(),
                          "tree_json": c.expr.to_json(), "horizon": c.expr.horizon})
            if c.new_trial:
                evals.append({"evaluation_id": f"{c.cid}-disc", "candidate_id": c.cid, "run_id": self.run_id,
                              "dataset_hash": dh, "horizon": c.expr.horizon, "period": "discovery",
                              "objectives_json": store.jdump({**o, "novelty": c.novelty}),
                              "metrics_json": store.jdump(m), "created_at": ts})
                fps.append({"candidate_id": c.cid, "dataset_hash": dh, "fingerprint_json": store.jdump(r.fingerprint),
                            "niche": niche_key(r.niche)})
            if c.origin == "mutation" and c.parents:
                muts.append({"child_id": c.cid, "parent_id": c.parents[0], "run_id": self.run_id,
                             "generation": c.generation, "mutation_type": c.detail, "created_at": ts})
            if c.origin == "crossover" and len(c.parents) == 2:
                xos.append({"child_id": c.cid, "parent_a": c.parents[0], "parent_b": c.parents[1],
                            "run_id": self.run_id, "generation": c.generation, "detail": c.detail, "created_at": ts})
            if c.origin == "crossover+mutation" and len(c.parents) == 2:
                xos.append({"child_id": c.cid, "parent_a": c.parents[0], "parent_b": c.parents[1],
                            "run_id": self.run_id, "generation": c.generation, "detail": c.detail, "created_at": ts})
                muts.append({"child_id": c.cid, "parent_id": c.parents[0], "run_id": self.run_id,
                             "generation": c.generation, "mutation_type": c.detail.split("|")[-1], "created_at": ts})
            evs.append({"event_id": store.new_id("ev") + c.cid[-6:], "run_id": self.run_id, "candidate_id": c.cid,
                        "created_at": ts, "kind": "status_change", "actor": "engine",
                        "payload_json": store.jdump({"from": None, "to": c.status, "generation": c.generation})})
        for e in self._pending_events:
            evs.append({"event_id": store.new_id("ev") + str(len(evs)), "run_id": self.run_id, "created_at": ts,
                        "actor": "engine", **e})
        self._pending_events = []
        for a in archive_rows:
            a.update({"run_id": self.run_id, "dataset_hash": dh, "is_null": self.is_null, "inserted_at": ts})
        store.write_generation(
            self.db, candidates=pd.DataFrame(rows), trees=pd.DataFrame(trees), evaluations=pd.DataFrame(evals),
            fingerprints=pd.DataFrame(fps), mutations=pd.DataFrame(muts), crossovers=pd.DataFrame(xos),
            archive=pd.DataFrame(archive_rows), events=pd.DataFrame(evs), generation_row=gen_row,
            run_fields={"generations_done": gen, "n_evaluated": self.n_evaluated, "n_new_trials": self.n_new_trials,
                        "n_duplicates": self.n_duplicates, "eval_seconds": self.eval_seconds,
                        "heartbeat_at": store.now()},
            rank_updates=rank_updates)
        if not self.is_null:
            from ai_research.experiment_ledger import record_experiment
            record_experiment(self.db, None, "sade_generation", None,
                              {"run_id": self.run_id, "generation": gen, "mode": self.cfg.mode, "seed": self.cfg.seed,
                               "dataset_hash": dh, "n_new_trials": sum(c.new_trial for c in new),
                               "candidate_ids_first_last": [new[0].cid, new[-1].cid] if new else []},
                              {"best_predictive": gen_row.get("best_predictive"),
                               "n_interesting": gen_row.get("n_interesting")}, status="recorded",
                              notes="Stochastic discovery generation (bookkeeping; trials counted per candidate)")

    # ------------------------------------------------------------------ archive
    def _archive(self, gen: int, new: list[Candidate]) -> list[dict]:
        cands = [(c.cid, c.result.fingerprint, c.novelty, c.result.objectives["predictive"], c.expr.complexity(),
                  c.result.niche) for c in new if c.valid and c.duplicate_of is None]
        added, elites, displaced = self.archive.consider(cands)
        rows = []
        for e in added + elites:
            rows.append({"archive_id": f"arc_{e.kind[:3]}_{e.candidate_id}", "candidate_id": e.candidate_id,
                         "archive_type": e.kind, "niche": e.niche,
                         "niche_label": niche_label(tuple(int(x) for x in e.niche)), "quality": e.quality,
                         "novelty": e.novelty, "generation": gen})
        for old, newc, k in displaced:
            self._pending_events.append({"candidate_id": old, "kind": "elite_displaced",
                                         "payload_json": json.dumps({"niche": k, "by": newc, "generation": gen})})
        archived = {e.candidate_id for e in added + elites}
        for c in new:
            if c.status == "evaluated":
                if self._is_interesting(c):
                    c.status = "interesting"
                elif c.cid in archived:
                    c.status = "novelty_archived"
        return rows

    # ------------------------------------------------------------------ control
    def _control(self) -> str:
        if self.db is None:
            return "run"
        from stochastic_discovery.registry import store
        c = store.get_control(self.db, self.run_id)
        while c == "pause":
            store.update_run(self.db, self.run_id, status="paused", heartbeat_at=store.now())
            time.sleep(1.0)
            c = store.get_control(self.db, self.run_id)
        if c == "run":
            store.update_run(self.db, self.run_id, status="running")
        return c

    def _gen_row(self, gen: int, pop: list[Candidate], new: list[Candidate], stats: dict, t0: float) -> dict:
        pv = [c.result.objectives["predictive"] for c in pop if c.valid]
        fps = np.array([c.result.fingerprint for c in pop if c.valid])
        best = max((c for c in pop if c.valid), key=lambda c: c.result.objectives["predictive"], default=None)
        return {"run_id": self.run_id, "generation": gen, "created_at": pd.Timestamp.now("UTC").tz_localize(None),
                "n_population": len(pop), "n_offspring": len(new), "n_valid": sum(c.valid for c in new),
                "n_duplicates": sum(c.duplicate_of is not None for c in new),
                "n_new_trials": sum(c.new_trial for c in new), "n_mutations": stats.get("mutations", 0),
                "n_crossovers": stats.get("crossovers", 0), "n_immigrants": stats.get("immigrants", 0),
                "n_failed_variation": stats.get("failed", 0),
                "best_predictive": float(max(pv)) if pv else None,
                "median_predictive": float(np.median(pv)) if pv else None,
                "mean_novelty": float(np.mean([c.novelty for c in pop if c.valid])) if pv else None,
                "diversity": diversity(fps, self.cfg.distance_metric) if len(fps) else 0.0,
                "mean_complexity": float(np.mean([c.expr.complexity() for c in pop])),
                "archive_size": len(self.archive.entries), "elite_cells": len(self.archive.elites),
                "novelty_threshold": self.archive.threshold,
                "n_interesting": sum(c.status == "interesting" for c in new),
                "survivors_json": json.dumps([c.cid for c in pop]),
                "stats_json": json.dumps({**stats, "best_formula": best.expr.formula() if best else None,
                                          "best_id": best.cid if best else None}),
                "elapsed_seconds": time.perf_counter() - t0}

    # ------------------------------------------------------------------ main loop
    def run(self) -> RunSummary:
        cfg = self.cfg
        t_start = time.perf_counter()
        from stochastic_discovery.registry import store
        if self.db is not None:
            if store.get_run(self.db, self.run_id) is None:
                store.create_run(self.db, self.run_id, cfg.mode, cfg.to_json(), cfg.seed, self.ds.name,
                                 self.ds.meta.get("dataset_hash", ""), str(self.ds.meta.get("data_version", "")),
                                 self.is_null, self.null_kind, status="running")
            store.update_run(self.db, self.run_id, status="running", pid=os.getpid(), started_at=store.now())
        evaluator = BatchEvaluator(self.ds, self.st, cfg.n_workers)
        status = "completed"
        try:
            self._emit("reference signals", 0.0)
            self.ref_fps = self._reference_fingerprints()
            if cfg.validation_selection:
                self._vs_setup()
            seeds = self._load_db_state() if self.use_db_archive else []
            pop: list[Candidate] = []
            for e in seeds:
                if self._unique(e):
                    pop.append(Candidate(self._new_id(0), e, 0, "seed"))
            if seeds:
                self._pending_events.append({"candidate_id": None, "kind": "seeded_from_archive",
                                             "payload_json": json.dumps([e.key() for e in seeds])})
            while len(pop) < cfg.population_size:
                c = self._random_unique(0, "init")
                if c is None:
                    break
                pop.append(c)
            self._emit("evaluating initial population", 0.02)
            t0 = time.perf_counter()
            self._evaluate(pop, evaluator)
            self._update_novelty(pop)
            arch_rows = self._archive(0, pop)
            F = self._objective_matrix(pop)
            rank, _ = rank_and_crowding(F)
            gen_row = self._gen_row(0, pop, pop, {"immigrants": 0}, t0)
            self.history.append(gen_row)
            self._persist(0, pop, pop, gen_row, arch_rows, {c.cid: int(r) for c, r in zip(pop, rank)})
            for gen in range(1, cfg.generations + 1):
                ctl = self._control()
                if ctl == "terminate":
                    status = "terminated"
                    break
                if cfg.max_evaluations and self.n_evaluated >= cfg.max_evaluations:
                    status = "budget_exhausted"
                    break
                if cfg.max_minutes and (time.perf_counter() - t_start) / 60 >= cfg.max_minutes:
                    status = "budget_exhausted"
                    break
                t0 = time.perf_counter()
                self._emit(f"generation {gen}/{cfg.generations}", gen / max(cfg.generations, 1))
                live = [c for c in pop if c.valid and c.duplicate_of is None] or pop
                F = self._objective_matrix(live)
                nov = np.array([c.novelty for c in live])
                select, _, _ = make_parent_selector(cfg.selection_method, F, nov, cfg.tournament_size)
                n_imm = int(round(cfg.immigrant_rate * cfg.population_size))
                stats = {"mutations": 0, "crossovers": 0, "immigrants": 0, "failed": 0}
                offspring: list[Candidate] = []
                tries = 0
                while len(offspring) < cfg.population_size - n_imm and tries < 30 * cfg.population_size:
                    tries += 1
                    pa = live[select(self.rng)]
                    kids: list[tuple[Expression, tuple, str, str]] = []
                    if self.rng.random() < cfg.crossover_rate and len(live) > 1:
                        pb = live[select(self.rng)]
                        c1, c2, detail, ok = crossover(self.g, pa.expr, pb.expr, self.rng)
                        if ok:
                            stats["crossovers"] += 1
                            kids += [(c1, (pa.cid, pb.cid), "crossover", detail),
                                     (c2, (pb.cid, pa.cid), "crossover", detail)]
                        else:
                            stats["failed"] += 1
                    if not kids:
                        kids = [(pa.expr, (pa.cid,), "mutation", "")]
                    for e, parents, origin, detail in kids:
                        if self.rng.random() < cfg.mutation_rate or origin == "mutation":
                            e2, kind, ok = mutate(self.g, e, self.rng, cfg.mutation_weights)
                            if ok:
                                stats["mutations"] += 1
                                if origin == "crossover":
                                    origin, detail = "crossover+mutation", f"{detail}|{kind}"
                                else:
                                    detail = kind
                                e = e2
                            elif origin == "mutation":
                                stats["failed"] += 1
                                continue
                        if self._unique(e) and len(offspring) < cfg.population_size - n_imm:
                            offspring.append(Candidate(self._new_id(gen), e, gen, origin, parents, detail))
                for _ in range(n_imm):
                    c = self._random_unique(gen, "immigrant")
                    if c:
                        offspring.append(c)
                        stats["immigrants"] += 1
                self._evaluate(offspring, evaluator)
                combined = pop + offspring
                self._update_novelty(combined)
                arch_rows = self._archive(gen, offspring)
                F = self._objective_matrix(combined)
                nov = np.array([c.novelty for c in combined])
                valid = np.array([c.valid and c.duplicate_of is None for c in combined])
                keep = list(survivors(F, nov, valid, cfg.population_size, cfg.novelty_weight))
                # forced elites by predictive objective
                elite = sorted([i for i in range(len(combined)) if valid[i]],
                               key=lambda i: -combined[i].result.objectives["predictive"])[: cfg.elite_count]
                if cfg.validation_selection and gen % cfg.vs_every == 0:
                    vel = self._validation_elites(gen, combined, valid, stats)
                    if vel:
                        elite = vel  # validation-guided elitism replaces the OOS-t elites this generation
                for i in elite:
                    if i not in keep:
                        keep[-1 - elite.index(i)] = i
                pop = [combined[i] for i in dict.fromkeys(keep)]
                rank, _ = rank_and_crowding(F)
                gen_row = self._gen_row(gen, pop, offspring, stats, t0)
                self.history.append(gen_row)
                self._persist(gen, offspring, pop, gen_row, arch_rows,
                              {combined[i].cid: int(rank[i]) for i in range(len(combined))})
                for c in combined:
                    self.all[c.cid] = c
            for c in pop:
                self.all[c.cid] = c
        except Exception as e:
            status = "failed"
            if self.db is not None:
                store.update_run(self.db, self.run_id, status="failed", message=f"{type(e).__name__}: {e}"[:500],
                                 finished_at=store.now())
            raise
        finally:
            evaluator.close()
        scored = [c for c in self.all.values() if c.valid and c.duplicate_of is None]
        best = sorted(scored, key=lambda c: -c.result.objectives["predictive"])[:10]
        pars = None
        if best:
            top = best[0].result.objectives["predictive"]
            near = [c for c in scored if c.result.objectives["predictive"] >= top - 0.5]
            p = min(near, key=lambda c: (c.expr.complexity(), -c.result.objectives["predictive"]))
            pars = {"candidate_id": p.cid, "formula": p.expr.formula(), "sexpr": p.expr.key(),
                    "predictive": p.result.objectives["predictive"], "complexity": p.expr.complexity()}
        summ = RunSummary(self.run_id, status, len(self.history) - 1, self.n_evaluated, self.n_new_trials,
                          self.n_duplicates,
                          [{"candidate_id": c.cid, "formula": c.expr.formula(), "sexpr": c.expr.key(),
                            **c.result.objectives, "novelty": c.novelty,
                            "oos_ic": c.result.metrics.get("oos_ic"), "status": c.status} for c in best],
                          self.history, len(self.archive.entries), len(self.archive.elites),
                          time.perf_counter() - t_start,
                          [c.result.objectives["predictive"] for c in self.hash_owner.values()], pars)
        if self.db is not None:
            store.update_run(self.db, self.run_id, status=status, finished_at=store.now(),
                             summary_json=store.jdump({k: v for k, v in summ.__dict__.items()
                                                       if k not in ("history", "all_predictive")}))
        self._emit("done", 1.0)
        return summ
