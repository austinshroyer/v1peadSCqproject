"""Vectorised tree evaluation with subtree memoisation.

Each subtree is keyed by its canonical S-expression; repeated subtrees across a
population (very common after crossover) are computed once per worker. The
memo is a bounded LRU so memory stays flat on a laptop.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

from stochastic_discovery.expressions.context import EvalContext
from stochastic_discovery.expressions.expression_tree import Expression, Node
from stochastic_discovery.expressions.operators import REGISTRY, apply


class Memo:
    def __init__(self, max_items: int = 384):
        self.max_items = max_items
        self.d: OrderedDict[str, np.ndarray] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, k):
        v = self.d.get(k)
        if v is not None:
            self.d.move_to_end(k)
            self.hits += 1
        else:
            self.misses += 1
        return v

    def put(self, k, v):
        self.d[k] = v
        if len(self.d) > self.max_items:
            self.d.popitem(last=False)


def _eval(node: Node, ctx: EvalContext, memo: Memo | None) -> tuple[np.ndarray, str]:
    if node.kind == "const":
        return np.full(ctx.n, float(node.value)), node.sexpr()
    if node.kind == "var":
        return ctx.var(node.name), node.name
    key = node.sexpr()
    if memo is not None:
        hit = memo.get(key)
        if hit is not None:
            return hit, key
    args = [_eval(c, ctx, memo)[0] for c in node.children]
    out = apply(REGISTRY[node.name], ctx, args, node.params)
    out.setflags(write=False)
    if memo is not None:
        memo.put(key, out)
    return out, key


def evaluate(expr: Expression | Node, ctx: EvalContext, memo: Memo | None = None) -> np.ndarray:
    node = expr.root if isinstance(expr, Expression) else expr
    return _eval(node, ctx, memo)[0]
