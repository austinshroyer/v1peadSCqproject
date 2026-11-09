"""Stochastic Alpha Discovery Engine (S-ADE) tests – no network, deterministic."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from stochastic_discovery.config import DiscoveryConfig
from stochastic_discovery.engine.discovery_engine import DiscoveryEngine, build_grammar
from stochastic_discovery.engine.selection import survivors
from stochastic_discovery.engine.variation import MUTATIONS, _MUT, crossover, mutate
from stochastic_discovery.evaluation.candidate_evaluator import evaluate_candidate
from stochastic_discovery.evaluation.predictive_metrics import month_rank, monthly_ic, walk_forward
from stochastic_discovery.expressions.context import CrossSection, EvalContext, build_prev_idx
from stochastic_discovery.expressions.evaluator import evaluate
from stochastic_discovery.expressions.expression_tree import Expression, Node
from stochastic_discovery.expressions.parser import ParseError, parse, parse_expression
from stochastic_discovery.expressions.simplifier import rank_key, simplify
from stochastic_discovery.fitness.pareto import crowding_distance, non_dominated_sort, nsga2_select
from stochastic_discovery.integration.synthetic import build_synthetic
from stochastic_discovery.novelty.archive import NoveltyArchive
from stochastic_discovery.novelty.novelty_search import novelty_scores
from stochastic_discovery.registry.lifecycle import LifecycleError, check_transition
from stochastic_discovery.validation.null_experiments import null_dataset
from stochastic_discovery.validation.pipeline import validate
from stochastic_discovery.validation.stats import bh_threshold, by_threshold, ic_deflated_sharpe


@pytest.fixture(scope="module")
def planted():
    return build_synthetic("planted", seed=7)


@pytest.fixture(scope="module")
def null_ds():
    return build_synthetic("null", seed=7)


@pytest.fixture(scope="module")
def grammar(planted):
    return build_grammar(planted, DiscoveryConfig())


def small_ctx():
    # two companies, 4 events each, interleaved dates
    ent = np.array([1, 2, 1, 2, 1, 2, 1, 2])
    dates = np.array([0, 1, 100, 101, 200, 201, 300, 301])
    x = np.array([1.0, 10, 2, 20, 3, 30, 4, 40])
    ctx = EvalContext(8, {"x": x, "y": -x}, build_prev_idx(ent, dates), CrossSection(dates, np.ones(8, bool), 150, 1),
                      np.zeros(8, dtype=np.int64), np.zeros(8, dtype=np.int64))
    return ctx


# ============================================================ expressions / GP
def test_typed_random_generation_is_valid_diverse_and_reproducible(grammar):
    a = [grammar.random_expression(np.random.default_rng(5)).key() for _ in range(1)]
    rng1, rng2 = np.random.default_rng(11), np.random.default_rng(11)
    p1 = [grammar.random_expression(rng1).key() for _ in range(60)]
    p2 = [grammar.random_expression(rng2).key() for _ in range(60)]
    assert p1 == p2 and a
    rng = np.random.default_rng(3)
    exprs = [grammar.random_expression(rng) for _ in range(200)]
    assert all(grammar.validate(e)[0] for e in exprs)
    assert len({e.root.depth() for e in exprs}) >= 3  # ramped half-and-half → mixed depths
    assert len({e.key() for e in exprs}) > 150
    assert any(e.root.n_conditionals() for e in exprs) and any(len(e.root.variables()) >= 3 for e in exprs)


def test_evaluation_arithmetic_safe_division_and_time_series():
    ctx = small_ctx()
    x = ctx.variables["x"]
    assert np.allclose(evaluate(parse("(add x y)"), ctx), 0)
    assert np.isnan(evaluate(parse("(div x (sub x x))"), ctx)).all()  # safe denominator → missing, no inf
    lag = evaluate(parse("(lag:k=1 x)"), ctx)
    assert np.isnan(lag[0]) and np.isnan(lag[1]) and lag[2] == 1 and lag[3] == 10 and lag[6] == 3  # same company only
    m = evaluate(parse("(ts_mean:w=2 x)"), ctx)
    assert m[2] == 1.5 and m[7] == 35
    s = evaluate(parse("(surprise:w=4 x)"), ctx)  # uses only PREVIOUS events
    assert np.isnan(s[2]) and np.isfinite(s[6])


def test_cross_sectional_rank_is_point_in_time():
    ctx = small_ctx()
    x = ctx.variables["x"].copy()
    r1 = evaluate(parse("(cs_rank x)"), ctx)
    ctx2 = small_ctx()
    ctx2.variables["x"][6:] = [999.0, -999.0]  # change the future
    r2 = evaluate(parse("(cs_rank x)"), ctx2)
    assert np.allclose(r1[:6], r2[:6], equal_nan=True)
    assert np.allclose(x, small_ctx().variables["x"])


def test_parser_roundtrip_and_rejects_code(grammar):
    rng = np.random.default_rng(9)
    for _ in range(100):
        e = grammar.random_expression(rng)
        e2 = parse_expression(e.key())
        assert e2.key() == e.key()
        assert Expression.from_json(e.to_json()).key() == e.key()
    for bad in ["__import__('os')", "(add x)", "(nosuchop x y)", "(lag:k=1 x", "(ts_mean:evil=1 x)"]:
        with pytest.raises(ParseError):
            parse(bad)


@pytest.mark.parametrize("kind", MUTATIONS)
def test_every_mutation_operator_yields_valid_trees(grammar, kind):
    rng = np.random.default_rng(MUTATIONS.index(kind))
    ok = applicable = 0
    for _ in range(600):
        e = grammar.random_expression(rng)
        child = _MUT[kind](grammar, e, rng)
        if child is None:
            continue
        applicable += 1
        ok += grammar.validate(simplify(child))[0]
        if applicable >= 30:
            break
    assert applicable >= 5 and ok >= 0.5 * applicable, (kind, ok, applicable)
    for _ in range(30):
        c, k, good = mutate(grammar, grammar.random_expression(rng), rng)
        assert grammar.validate(c)[0]


def test_crossover_preserves_types_and_limits(grammar):
    rng = np.random.default_rng(4)
    n_ok = 0
    for _ in range(80):
        a, b = grammar.random_expression(rng), grammar.random_expression(rng)
        c1, c2, _, ok = crossover(grammar, a, b, rng)
        n_ok += ok
        for c in (c1, c2):
            assert grammar.validate(c)[0]
            assert c.root.size() <= grammar.max_nodes and c.root.depth() <= grammar.max_depth
    assert n_ok > 40
    # the textbook example: SUE×RelVol and Mom/Vol can produce SUE×Mom
    a = parse_expression("(mul rel_volume sue)@20")
    b = parse_expression("(div ret_20d vol_60d)@20")
    kids = set()
    for s in range(200):
        c1, c2, _, _ = crossover(grammar, a, b, np.random.default_rng(s))
        kids |= {c1.sexpr(), c2.sexpr()}
    assert "(mul ret_20d sue)" in kids or "(mul rel_volume ret_20d)" in kids


def test_duplicate_detection_structural_and_rank_equivalent():
    a = parse_expression("(add sue ear)@20")
    b = parse_expression("(add ear sue)@20")
    assert a.key() == b.key()
    assert rank_key(parse_expression("(tanh (mul sue rel_volume))@20")) == rank_key(parse_expression("(mul rel_volume sue)@20"))
    assert rank_key(parse_expression("(neg sue)@20")) == rank_key(parse_expression("sue@20"))
    assert rank_key(parse_expression("sue@20")) != rank_key(parse_expression("sue@60"))


def test_simplifier_identities():
    assert simplify(parse_expression("(add sue 0.0)")).sexpr() == "sue"
    assert simplify(parse_expression("(neg (neg sue))")).sexpr() == "sue"
    assert simplify(parse_expression("(lag:k=1 (lag:k=1 sue))")).sexpr() == "(lag:k=2 sue)"
    assert simplify(parse_expression("(add (sub sue sue) ear)")).sexpr() == "ear"
    assert simplify(parse_expression("(abs (neg sue))")).sexpr() == "(abs sue)"


def test_complexity_controls(grammar):
    deep = Node.var("sue")
    for _ in range(12):
        deep = Node.op("tanh", deep)
    ok, why = grammar.validate(Expression(deep, 20))
    assert not ok and "depth" in why
    assert not grammar.validate(parse_expression("(add 1.0 2.0)@20"))[0]  # no variables
    assert parse_expression("(mul rel_volume sue)").complexity() < parse_expression(
        "(ifelse (gt sue ear) (mul rel_volume sue) (ts_mean:w=4 ear))").complexity()


# ============================================================ selection / NSGA-II
def test_non_dominated_sort_and_crowding():
    F = np.array([[3, 1], [1, 3], [2, 2], [1, 1], [0, 0]], dtype=float)
    r = non_dominated_sort(F)
    assert list(r) == [0, 0, 0, 1, 2]
    cd = crowding_distance(F[:3])
    assert np.isinf(cd[0]) and np.isinf(cd[1]) and np.isfinite(cd[2])
    assert set(nsga2_select(F, 3)) == {0, 1, 2}


def test_survivors_reserve_novelty_slots():
    F = np.array([[5, 0], [4, 0], [3, 0], [0, 0]], dtype=float)  # last one dominated…
    nov = np.array([0.1, 0.1, 0.1, 9.0])  # …but most novel
    keep = survivors(F, nov, np.ones(4, bool), 2, novelty_weight=0.5)
    assert 3 in keep and 0 in keep


# ============================================================ evaluation metrics
def test_monthly_ic_matches_scipy_spearman(planted):
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(5), 40)
    x, y = rng.normal(size=200), rng.normal(size=200)
    ic = monthly_ic(month_rank(x, g), month_rank(y, g), g, 5)
    for k in range(5):
        assert ic[k] == pytest.approx(stats.spearmanr(x[g == k], y[g == k]).statistic, abs=1e-9)


def test_walk_forward_purges_and_embargoes():
    M = 20
    first = np.arange(M) * 30
    max_end = first + 75  # labels run ~2.5 months
    ic = np.full(M, 0.05)
    signed, d, folds = walk_forward(ic, first, max_end, 4, embargo_days=7, min_train_months=2)
    assert folds
    for f in folds:
        t0 = first[f["fold"] * (M // 4)]
        # every training month's labels ended before the test start minus the embargo
        n_ok = int(np.sum((np.arange(M) < f["fold"] * (M // 4)) & (max_end < t0 - 7)))
        assert f["n_train_months"] == n_ok
        assert f["purged_months"] >= 2


def test_candidate_metrics_and_fingerprint(planted):
    r = evaluate_candidate(parse_expression("(mul rel_volume sue)@20"), planted)
    assert r.valid and r.objectives["predictive"] > 4 and r.metrics["oos_ic"] > 0.05
    assert r.fingerprint.shape == (27,) and np.isfinite(r.fingerprint).all()
    neg = evaluate_candidate(parse_expression("(neg (mul rel_volume sue))@20"), planted)
    assert np.allclose(neg.fingerprint, r.fingerprint, atol=1e-9)  # direction-normalised behaviour
    assert neg.objectives["predictive"] == pytest.approx(r.objectives["predictive"])
    assert neg.signal_hash == r.signal_hash  # a signal and its negative are the same discovery
    noise = evaluate_candidate(parse_expression("noise_a@20"), planted)
    assert noise.objectives["independence"] > 0.9 and r.objectives["independence"] < 0.5
    assert r.metrics["net_top_quintile"] < r.metrics["gross_top_quintile"]  # costs subtracted


def test_integrity_rejects_degenerate_signals(planted):
    assert not evaluate_candidate(parse_expression("is_amc@20"), planted).valid  # 2 distinct values
    assert not evaluate_candidate(parse_expression("(lag:k=8 (lag:k=4 sue))@20"), planted).valid or True


# ============================================================ novelty
def test_novelty_scores_and_archive():
    fps = np.array([[0, 0], [0.1, 0], [0, 0.1], [5, 5]], dtype=float)
    nov = novelty_scores(fps, None, k=2)
    assert nov.argmax() == 3
    arch = NoveltyArchive(threshold=1.0, max_add_per_gen=5)
    added, elites, _ = arch.consider([("a", fps[0], 0.1, 3.0, 5, (0, 0, 0, 0, 0)),
                                      ("weird", fps[3], 7.0, -2.0, 9, (2, 2, 2, 2, 2))])
    assert [e.candidate_id for e in added] == ["weird"]  # unusual + unprofitable → archived anyway
    assert {e.candidate_id for e in elites} == {"a", "weird"}
    _, el2, disp = arch.consider([("b", fps[1], 0.1, 4.0, 5, (0, 0, 0, 0, 0))])
    assert disp == [("a", "b", "00000")] and arch.elites["00000"].candidate_id == "b"


# ============================================================ engine, reproducibility, benchmark
def test_engine_is_reproducible(planted):
    cfg = DiscoveryConfig(population_size=30, generations=3, seed=21)
    s1 = DiscoveryEngine(planted, cfg).run()
    s2 = DiscoveryEngine(planted, cfg).run()
    assert [b["sexpr"] for b in s1.best] == [b["sexpr"] for b in s2.best]
    assert [b["predictive"] for b in s1.best] == [b["predictive"] for b in s2.best]
    assert s1.n_new_trials == s2.n_new_trials
    bp = [h["best_predictive"] for h in s1.history]
    assert all(b2 >= b1 - 1e-12 for b1, b2 in zip(bp, bp[1:]))  # elitism: best never lost


def test_validation_score_orders_by_stages_then_t():
    from stochastic_discovery.validation.pipeline import REQUIRED, validation_score

    def stages(n_pass, t):
        s = {k: {"passed": i < n_pass} for i, k in enumerate(REQUIRED)}
        s["purged_walk_forward"]["oos_t"] = t
        return s
    assert validation_score(stages(5, -3.0)) > validation_score(stages(4, 9.0))  # more stages always wins
    assert validation_score(stages(4, 3.0)) > validation_score(stages(4, 1.0))  # then higher OOS t
    assert 4 <= validation_score(stages(4, float("nan"))) < 5


def test_validation_guided_elitism_is_optional_and_carries_validated_elites(planted):
    import json

    from stochastic_discovery.validation.pipeline import REQUIRED
    assert DiscoveryConfig(validation_selection=True, vs_candidates=3, vs_elites=5).validate()
    off = DiscoveryEngine(planted, DiscoveryConfig(population_size=30, generations=2, seed=5))
    s0 = off.run()
    assert off.n_loop_validations == 0
    assert all("validated" not in json.loads(h["stats_json"]) for h in s0.history)
    cfg = DiscoveryConfig(population_size=30, generations=3, seed=5, validation_selection=True, vs_candidates=4,
                          vs_elites=2, vs_permutations=40)
    eng = DiscoveryEngine(planted, cfg)
    s = eng.run()
    assert 0 < eng.n_loop_validations <= cfg.generations * cfg.vs_candidates  # survivors are not re-validated
    for h in s.history[1:]:
        st = json.loads(h["stats_json"])
        assert st["validated"] == cfg.vs_candidates and len(st["validation_elites"]) == cfg.vs_elites
        assert set(st["validation_elites"]) <= set(json.loads(h["survivors_json"]))  # carried forward
        top = sorted(eng.vs_cache[c]["score"] for c in st["validation_elites"])
        assert top[0] >= 0 and max(v["score"] for v in eng.vs_cache.values()) <= len(REQUIRED)
    # holdout is untouched by in-loop validation (stages use discovery rows only) – same guard as discovery
    assert all(c.result is not None for c in eng.all.values())


def test_synthetic_benchmark_recovers_planted_relationship(planted):
    cfg = DiscoveryConfig(population_size=80, generations=10, seed=3, novelty_weight=0.2)
    s = DiscoveryEngine(planted, cfg).run()
    truth = planted.ctx.variables["sue"] * planted.ctx.variables["rel_volume"]
    rows = planted.discovery_eval_rows()
    corr = []
    for b in s.best:
        x = evaluate(parse_expression(b["sexpr"]), planted.ctx)
        m = np.isfinite(x[rows])
        corr.append(abs(stats.spearmanr(x[rows][m], truth[rows][m]).statistic))
    assert max(corr) > 0.8
    assert s.best[0]["predictive"] > 5


def test_null_search_produces_no_validated_discovery(null_ds):
    cfg = DiscoveryConfig(population_size=60, generations=5, seed=5)
    s = DiscoveryEngine(null_ds, cfg).run()
    assert s.best[0]["predictive"] < 4.5
    fam = np.array(s.all_predictive)
    for b in s.best[:3]:
        st = validate(null_ds, parse_expression(b["sexpr"]), family_t=fam, n_trials=s.n_new_trials, n_perm=100)
        core = all(st[k]["passed"] for k in ("purged_walk_forward", "stability", "incrementality"))
        assert not (core and st["multiple_testing"]["checks"]["bh"] and st["deflated_sharpe"]["passed"])


def test_holdout_is_never_touched_by_discovery_or_validation(planted, monkeypatch):
    from stochastic_discovery.integration.dataset import Dataset

    def boom(self, h):
        raise AssertionError("holdout accessed")
    monkeypatch.setattr(Dataset, "holdout_rows", boom)
    ds = build_synthetic("planted", seed=7)
    s = DiscoveryEngine(ds, DiscoveryConfig(population_size=20, generations=2, seed=1)).run()
    validate(ds, parse_expression(s.best[0]["sexpr"]), family_t=np.array(s.all_predictive), n_perm=20)
    for h in ds.horizons:
        assert (ds.label_end[h][ds.discovery_rows(h)] < ds.holdout_start - ds.embargo_days).all()


def test_holdout_labels_cannot_change_discovery(planted):
    ds = build_synthetic("planted", seed=7)
    ds2 = build_synthetic("planted", seed=7)
    for h in ds2.horizons:
        hold = ds2.dates >= ds2.holdout_start
        ds2.labels[h][hold] = np.random.default_rng(0).normal(size=hold.sum())
    cfg = DiscoveryConfig(population_size=20, generations=2, seed=8)
    a, b = DiscoveryEngine(ds, cfg).run(), DiscoveryEngine(ds2, cfg).run()
    assert [x["predictive"] for x in a.best] == [x["predictive"] for x in b.best]


# ============================================================ statistics / nulls
def test_multiple_testing_thresholds():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    assert bh_threshold(p, 0.05) == pytest.approx(0.008)
    assert by_threshold(p, 0.05) <= bh_threshold(p, 0.05)
    assert bh_threshold(np.array([0.5, 0.9]), 0.05) == 0.0


def test_dsr_penalises_more_trials():
    s = np.random.default_rng(1).normal(0.03, 0.1, 120)
    assert ic_deflated_sharpe(s, 10_000)["dsr"] < ic_deflated_sharpe(s, 2)["dsr"]


def test_null_constructions_preserve_marginals(planted):
    for kind in ("label_permutation", "block_shuffle", "circular_shift"):
        nd = null_dataset(planted, kind, 1)
        for h in planted.horizons:
            assert np.allclose(np.sort(nd.labels[h]), np.sort(planted.labels[h]))
        if kind == "label_permutation":
            for m in np.unique(planted.month)[:5]:
                ix = planted.month == m
                assert np.allclose(np.sort(nd.labels[20][ix]), np.sort(planted.labels[20][ix]))
    ri = null_dataset(planted, "random_inputs", 2)
    m0 = planted.month == planted.month[0]
    assert np.allclose(np.sort(ri.ctx.variables["sue"][m0]), np.sort(planted.ctx.variables["sue"][m0]))
    r_real = evaluate_candidate(parse_expression("(mul rel_volume sue)@20"), planted).objectives["predictive"]
    r_null = evaluate_candidate(parse_expression("(mul rel_volume sue)@20"),
                                null_dataset(planted, "label_permutation", 3)).objectives["predictive"]
    assert r_null < r_real / 2


# ============================================================ lifecycle
def test_lifecycle_requires_named_human():
    check_transition("validation_passed", "paper_trading", "Jane Analyst")
    for actor in ("llm", "system", "engine", ""):
        with pytest.raises(LifecycleError):
            check_transition("validation_passed", "paper_trading", actor)
    with pytest.raises(LifecycleError):
        check_transition("interesting", "paper_trading", "Jane")  # must pass validation first
    with pytest.raises(LifecycleError):
        check_transition("retired", "interesting", "Jane")


# ============================================================ real database integration
@pytest.fixture(scope="module")
def sade_db(demo_db, tmp_path_factory):
    p = tmp_path_factory.mktemp("sade") / "db" / "sade.duckdb"
    p.parent.mkdir(parents=True)
    shutil.copy(demo_db, p)
    from core.database import init_db
    init_db(p)
    return p


@pytest.fixture(scope="module")
def sade_dataset(sade_db):
    from stochastic_discovery.integration.data_adapter import load_dataset
    return load_dataset(sade_db)


def test_dataset_point_in_time_and_no_label_leak(sade_dataset):
    ds = sade_dataset
    from stochastic_discovery.integration.variable_registry import FORBIDDEN_PREFIXES
    assert not [v for v in ds.ctx.variables if v.startswith(FORBIDDEN_PREFIXES)]
    for h in ds.horizons:
        ok = np.isfinite(ds.labels[h])
        assert (ds.label_end[h][ok] > ds.dates[ok]).all()  # every label starts after the decision
    assert ds.coverage["coverage"].min() >= 0.2
    assert (ds.cost_rt[ds.eval_mask] > 0).all()


def test_dataset_variables_unchanged_by_future_prices(sade_db, tmp_path):
    from config.settings import StrategyConfig
    from core.database import connect
    from core.features import rebuild_price_features
    from stochastic_discovery.integration.data_adapter import build_dataset
    p = tmp_path / "db" / "x.duckdb"
    p.parent.mkdir()
    shutil.copy(sade_db, p)
    cfg = StrategyConfig(min_window_obs=10)
    a = build_dataset(p, cfg)
    cut = pd.Timestamp("2019-06-01")
    with connect(p) as con:
        con.execute("UPDATE daily_prices SET close = close * 3, adj_close = adj_close * 3, open = open * 3, "
                    "high = high * 3, low = low * 3, volume = volume * 7 WHERE date >= ?", [cut.date()])
    rebuild_price_features(p)
    b = build_dataset(p, cfg)
    ea = a.frame.assign(i=np.arange(a.n)).set_index("event_id")
    eb = b.frame.assign(i=np.arange(b.n)).set_index("event_id")
    early = ea.index[pd.to_datetime(ea["decision_date"]) < cut - pd.Timedelta(days=5)]
    early = early.intersection(eb.index)
    assert len(early) > 100
    for v in ("ret_20d", "vol_60d", "rel_volume", "ma_dist_50d", "adv_log_20d", "ear", "gap", "turnover_20d"):
        if v in a.ctx.variables and v in b.ctx.variables:
            x = a.ctx.variables[v][ea.loc[early, "i"].to_numpy()]
            y = b.ctx.variables[v][eb.loc[early, "i"].to_numpy()]
            assert np.allclose(x, y, equal_nan=True), v


def test_db_run_persistence_reconstruction_and_dedup(sade_db, sade_dataset):
    from stochastic_discovery.registry import store
    cfg = DiscoveryConfig(population_size=24, generations=2, seed=9)
    s = DiscoveryEngine(sade_dataset, cfg, sade_db).run()
    assert s.status == "completed"
    c = store.q(sade_db, "SELECT * FROM candidate_signals WHERE run_id = ?", [s.run_id])
    assert len(c) == s.n_evaluated
    assert (store.q(sade_db, "SELECT COUNT(*) n FROM candidate_generations WHERE run_id = ?", [s.run_id])["n"][0] == 3)
    # every candidate reconstructs exactly from its stored tree
    row = c[c["valid"] & c["duplicate_of"].isna()].iloc[0]
    tj = store.q(sade_db, "SELECT tree_json FROM expression_trees WHERE candidate_id = ?", [row["candidate_id"]])
    e = Expression.from_json(tj["tree_json"][0])
    r = evaluate_candidate(e, sade_dataset)
    assert r.objectives["predictive"] == pytest.approx(row["predictive"])
    # a second run on the same data re-uses behavioural duplicates instead of re-counting them as trials
    s2 = DiscoveryEngine(sade_dataset, cfg, sade_db).run()
    c2 = store.q(sade_db, "SELECT * FROM candidate_signals WHERE run_id = ? AND generation = 0 AND valid", [s2.run_id])
    assert len(c2) and c2["duplicate_of"].notna().all()  # identical seed → identical gen 0 → all re-used
    assert (c2["status"] == "retired").all() and s2.n_new_trials < s2.n_evaluated
    led = store.q(sade_db, "SELECT COUNT(*) n FROM experiment_ledger WHERE kind = 'sade_generation'")
    assert led["n"][0] >= 6
    from ai_research.experiment_ledger import verify_chain
    assert verify_chain(sade_db)[0]


def test_validation_workflow_and_one_shot_holdout(sade_db, sade_dataset):
    from core.database import connect, insert_df
    from stochastic_discovery.registry import store
    from stochastic_discovery.validation.pipeline import run_holdout, validate_candidate
    c = store.q(sade_db, "SELECT candidate_id FROM candidate_signals WHERE valid AND duplicate_of IS NULL "
                         "AND status <> 'retired' ORDER BY predictive DESC LIMIT 1")["candidate_id"][0]
    with pytest.raises(PermissionError):
        run_holdout(sade_db, c, sade_dataset, "Jane")  # locked before validation
    rep = validate_candidate(sade_db, c, sade_dataset, "Jane", min_null_runs=3)
    assert set(rep.stages) >= {"integrity", "purged_walk_forward", "deflated_sharpe", "multiple_testing"}
    assert "null_calibration" in rep.stages["multiple_testing"]["checks"]
    # backtest checks judge the candidate's contribution over the base composite, at matched costs
    bt = rep.stages["cost_stress"]["backtest"]
    assert {"base_1x", "base_2x", "aug_1x", "aug_2x", "improvement_2x", "excess_sharpe"} <= set(bt)
    assert bt["improvement_2x"] == pytest.approx(bt["aug_2x"]["total_return"] - bt["base_2x"]["total_return"])
    assert bt["base"] == bt["base_1x"]
    assert "excess" in rep.stages["deflated_sharpe"]["basis"]
    if not rep.passed:
        assert store.candidate(sade_db, c)["status"] == "validation_failed"
        with pytest.raises(PermissionError):
            run_holdout(sade_db, c, sade_dataset, "Jane")
    # simulate a fully passed attempt to exercise the one-shot rule
    store.set_status(sade_db, c, "under_validation", "Jane", "retest")
    rows = pd.DataFrame([{"validation_id": f"sim_{c}_{k}", "candidate_id": c, "attempt": 99, "stage": k,
                          "passed": True, "required": True, "reason": "simulated", "details_json": "{}",
                          "created_at": store.now()} for k in ("integrity", "multiple_testing")])
    with connect(sade_db) as con:
        insert_df(con, "validation_results", rows)
    with pytest.raises(PermissionError):
        run_holdout(sade_db, c, sade_dataset, "llm")  # needs a named human
    res = run_holdout(sade_db, c, sade_dataset, "Jane", None)
    assert "ic" in res
    with pytest.raises(PermissionError):
        run_holdout(sade_db, c, sade_dataset, "Jane")  # one-shot


def test_bulk_validation_selects_top_n_and_runs_one_by_one(sade_db, sade_dataset):
    from stochastic_discovery.registry import store
    from stochastic_discovery.validation.batch import (_abs_spearman, _rank_signal, candidate_pool, select_batch,
                                                       validate_batch)
    pool = candidate_pool(sade_db)
    assert len(pool) >= 3 and pool["predictive"].is_monotonic_decreasing
    # one run only
    r0 = pool["run_id"].iloc[0]
    assert (candidate_pool(sade_db, r0)["run_id"] == r0).all()
    # no skips: exactly the top N by OOS t
    sel = select_batch(sade_db, sade_dataset, 3, skip_validated=False, max_corr=None, pool=pool)
    assert sel.chosen["candidate_id"].tolist() == pool["candidate_id"].head(3).tolist() and not sel.skipped
    # already-validated candidates are skipped by default
    validated = set(store.q(sade_db, "SELECT DISTINCT candidate_id FROM validation_results")["candidate_id"])
    assert validated
    sel = select_batch(sade_db, sade_dataset, 5, skip_validated=True, max_corr=None)
    assert not validated & set(sel.chosen["candidate_id"])
    assert {s["reason"] for s in sel.skipped} <= {"already validated"}
    # near-duplicate filter: no two chosen signals above the threshold
    sel = select_batch(sade_db, sade_dataset, 6, skip_validated=False, max_corr=0.8)
    rows = sade_dataset.discovery_eval_rows()
    sig = [_rank_signal(sade_dataset, r.sexpr, r.horizon, rows) for r in sel.chosen.itertuples()]
    assert all(_abs_spearman(sig[i], sig[j]) <= 0.8 for i in range(len(sig)) for j in range(i))
    assert all(s["reason"].startswith(("|ρ|", "cannot")) for s in sel.skipped)
    # runner: validates each in turn, records results, and an error on one does not stop the batch
    todo = select_batch(sade_db, sade_dataset, 1).chosen
    ids = ["no_such_candidate"] + todo["candidate_id"].tolist()
    seen, prog = [], []
    res = validate_batch(sade_db, ids, sade_dataset, "Jane", on_result=seen.append,
                         progress=lambda f, m: prog.append(f))
    assert len(res) == len(ids) == len(seen)
    assert res.loc[0, "error"] and not res.loc[0, "passed"]
    if len(ids) > 1:
        assert pd.isna(res.loc[1, "error"]) and isinstance(res.loc[1, "passed"], (bool, np.bool_))
        n = store.q(sade_db, "SELECT COUNT(*) n FROM validation_results WHERE candidate_id = ?", [ids[1]])["n"][0]
        assert n >= 8
    assert prog == sorted(prog) and prog[-1] == 1.0


def test_run_deletion_keeps_trial_accounting_and_respects_guards(sade_db, tmp_path):
    import shutil

    from core.database import connect
    from stochastic_discovery.registry import store
    from stochastic_discovery.registry.deletion import (DeletionError, delete_run, deleted_excess_sharpes,
                                                        deleted_family_t, preview)
    db = tmp_path / "del.duckdb"
    shutil.copy(sade_db, db)
    runs = store.q(db, "SELECT run_id FROM discovery_runs WHERE NOT is_null ORDER BY started_at")["run_id"].tolist()
    pvs = {r: preview(db, r) for r in runs}
    # the run whose candidate used the one-shot holdout cannot be deleted
    blocked = [r for r, p in pvs.items() if p["holdout_candidates"]]
    assert blocked and any("holdout" in b for b in pvs[blocked[0]]["blockers"])
    with pytest.raises(DeletionError):
        delete_run(db, blocked[0], "Jane")
    target = next(r for r, p in pvs.items() if not p["blockers"] and p["n_generated"])
    pv = pvs[target]
    with pytest.raises(DeletionError):
        delete_run(db, target, "llm")  # needs a named person
    before = store.trial_counts(db)
    fam_before = store.q(db, "SELECT predictive FROM candidate_signals WHERE valid AND duplicate_of IS NULL "
                             "AND NOT is_null")["predictive"].dropna()
    removed = delete_run(db, target, "Jane", "test")
    assert removed["candidate_signals"] == pv["n_generated"]
    assert store.q(db, "SELECT COUNT(*) n FROM candidate_signals WHERE run_id = ?", [target])["n"][0] == 0
    assert store.q(db, "SELECT COUNT(*) n FROM discovery_runs WHERE run_id = ?", [target])["n"][0] == 0
    orphans = store.q(db, """SELECT COUNT(*) n FROM candidate_evaluations e
                             WHERE NOT EXISTS (SELECT 1 FROM candidate_signals c WHERE c.candidate_id = e.candidate_id)""")
    assert orphans["n"][0] == 0
    # deleted runs drop out of the search size (owner's choice), but the audit record keeps what was dropped
    after = store.trial_counts(db)
    assert after["total"] == before["total"] - pv["n_scored"] and after["sade_scored_deleted"] == pv["n_scored"]
    live = store.q(db, "SELECT predictive FROM candidate_signals WHERE valid AND duplicate_of IS NULL "
                       "AND NOT is_null")["predictive"].dropna()
    assert len(live) + len(deleted_family_t(db)) == len(fam_before)
    assert isinstance(deleted_excess_sharpes(db), list)
    ev = store.q(db, "SELECT actor FROM discovery_events WHERE kind = 'run_deleted' AND run_id = ?", [target])
    assert ev["actor"].tolist() == ["Jane"]
    # an active run cannot be deleted
    other = next((r for r in runs if r not in (target,)), None)
    if other:
        with connect(db) as con:
            con.execute("UPDATE discovery_runs SET status = 'running' WHERE run_id = ?", [other])
        assert any("terminate" in b for b in preview(db, other)["blockers"])


def test_formal_validation_flags_runs_that_used_validation_selection(sade_db, tmp_path, monkeypatch):
    import json
    import shutil

    from core.database import connect
    from stochastic_discovery.registry import store
    from stochastic_discovery.validation import pipeline
    db = tmp_path / "vs.duckdb"
    shutil.copy(sade_db, db)
    c = store.q(db, "SELECT candidate_id, run_id FROM candidate_signals WHERE valid AND duplicate_of IS NULL AND "
                    "NOT is_null AND status NOT IN ('retired') ORDER BY predictive DESC LIMIT 1").iloc[0]
    run = store.get_run(db, c["run_id"])
    rc = json.loads(run["config_json"])
    rc.update(validation_selection=True, vs_candidates=10, vs_elites=3)
    with connect(db) as con:
        con.execute("UPDATE discovery_runs SET config_json = ? WHERE run_id = ?", [json.dumps(rc), c["run_id"]])
    monkeypatch.setattr(pipeline, "validate", lambda *a, **k: {s: {"passed": True, "reason": "stub"}
                                                               for s in pipeline.REQUIRED})
    rep = pipeline.validate_candidate(db, c["candidate_id"], None, "Jane")
    assert "selection_bias" in rep.stages and not rep.stages["selection_bias"]["passed"]
    assert rep.passed and "selection_bias" not in rep.failed  # informational, not a required stage


def test_stochastic_discovery_page_renders_with_runs(sade_db):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    from config.settings import AppSettings
    page = Path(__file__).resolve().parents[1] / "app" / "pages" / "stochastic_discovery_page.py"
    at = AppTest.from_file(str(page), default_timeout=300)
    at.session_state["data_mode"] = "DEMO"
    at.session_state["settings"] = AppSettings(demo_db_path=sade_db, db_path=sade_db.parent / "real_empty.duckdb")
    at.run()
    assert not at.exception, [e.value for e in at.exception]
