"""Batch candidate evaluation – serial or across local worker processes.

Workers receive the dataset once (initializer) and keep their own subtree
memo. Work is shipped as serialised expressions (JSON), so the same interface
could later be backed by a distributed queue without touching the engine.
"""
from __future__ import annotations

import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from stochastic_discovery.evaluation.candidate_evaluator import EvalResult, EvalSettings, compute_signal, score
from stochastic_discovery.expressions.evaluator import Memo
from stochastic_discovery.expressions.expression_tree import Expression
from stochastic_discovery.integration.dataset import Dataset

_DS: Dataset | None = None
_ST: EvalSettings | None = None
_MEMO: Memo | None = None


def _init(ds_bytes: bytes, st: EvalSettings) -> None:
    global _DS, _ST, _MEMO
    _DS = pickle.loads(ds_bytes)
    _ST = st
    _MEMO = Memo()


def _work(expr_json: str) -> EvalResult:
    e = Expression.from_json(expr_json)
    x, res = compute_signal(e, _DS, _MEMO, _ST)
    if res.valid:
        res = score(e, x, _DS, res, _ST)
    return res


def default_workers() -> int:
    return max(1, min(4, (os.cpu_count() or 2) - 1))


class BatchEvaluator:
    def __init__(self, ds: Dataset, st: EvalSettings, n_workers: int = 1):
        self.ds, self.st, self.n_workers = ds, st, max(1, int(n_workers))
        self.memo = Memo()
        self.pool = None
        if self.n_workers > 1:
            self.pool = ProcessPoolExecutor(self.n_workers, mp_context=get_context("spawn"), initializer=_init,
                                            initargs=(pickle.dumps(ds, protocol=pickle.HIGHEST_PROTOCOL), st))

    def run(self, exprs: list[Expression], known_hashes: set[str]) -> list[EvalResult]:
        """Evaluate a batch. In serial mode, signals whose behavioural hash is already known are not scored."""
        if self.pool is not None:
            chunk = max(1, len(exprs) // (self.n_workers * 4))
            return list(self.pool.map(_work, [e.to_json() for e in exprs], chunksize=chunk))
        out = []
        for e in exprs:
            x, res = compute_signal(e, self.ds, self.memo, self.st)
            if res.valid and res.signal_hash not in known_hashes:
                res = score(e, x, self.ds, res, self.st)
            out.append(res)
        return out

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None
