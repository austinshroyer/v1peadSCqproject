"""Typed grammar: random tree construction (full / grow / ramped half-and-half) and validation.

Sampling is category-balanced: a variable is drawn by first drawing a variable
category (earnings, price, volume, …) uniformly, then a variable inside it, and
operators likewise by category. Otherwise families with many members (e.g. 20
price-window variables) would dominate the search.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from stochastic_discovery.expressions.expression_tree import Expression, Node
from stochastic_discovery.expressions.operators import BOOL, NUM, REGISTRY, Operator

CONST_CHOICES = (-1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
HORIZONS = (5, 10, 20, 40, 60)


@dataclass
class Grammar:
    var_types: dict[str, str]  # name -> num|bool
    var_category: dict[str, str]
    operators: dict[str, Operator]
    max_depth: int = 6
    max_nodes: int = 30
    init_min_depth: int = 2
    init_max_depth: int = 4
    p_const: float = 0.08
    horizons: tuple[int, ...] = HORIZONS
    families: dict[str, list[str]] = field(default_factory=dict)  # var -> same-family vars (other windows)

    def __post_init__(self):
        self._vars_by_type_cat: dict[str, dict[str, list[str]]] = {NUM: {}, BOOL: {}}
        for v, t in self.var_types.items():
            self._vars_by_type_cat[t].setdefault(self.var_category.get(v, "other"), []).append(v)
        self._ops_by_ret_cat: dict[str, dict[str, list[str]]] = {NUM: {}, BOOL: {}}
        for k, o in self.operators.items():
            self._ops_by_ret_cat[o.ret].setdefault(o.category, []).append(k)
        if not self._vars_by_type_cat[NUM]:
            raise ValueError("grammar needs at least one numeric variable")

    # ------------------------------------------------------------------ sampling helpers
    def random_var(self, rng: np.random.Generator, typ: str = NUM, exclude: str | None = None) -> str | None:
        cats = self._vars_by_type_cat[typ]
        if not cats:
            return None
        cat = list(cats)[rng.integers(len(cats))]
        pool = [v for v in cats[cat] if v != exclude] or cats[cat]
        return pool[rng.integers(len(pool))]

    def random_const(self, rng: np.random.Generator) -> float:
        if rng.random() < 0.6:
            return float(CONST_CHOICES[rng.integers(len(CONST_CHOICES))])
        return float(np.round(rng.uniform(-2, 2), 2))

    def random_params(self, rng: np.random.Generator, op: Operator) -> dict:
        return {k: (v[rng.integers(len(v))]) for k, v in op.params.items()}

    def random_op(self, rng: np.random.Generator, ret: str, depth_left: int, arity: int | None = None,
                  exclude: str | None = None) -> Operator | None:
        cats = self._ops_by_ret_cat[ret]
        names = []
        for cat, ops in cats.items():
            for k in ops:
                o = self.operators[k]
                if k == exclude or (arity is not None and o.arity != arity):
                    continue
                # BOOL arguments need room for a comparison below them
                if BOOL in o.arg_types and depth_left < 3:
                    continue
                names.append((cat, k))
        if not names:
            return None
        cat_list = sorted({c for c, _ in names})
        cat = cat_list[rng.integers(len(cat_list))]
        pool = [k for c, k in names if c == cat]
        return self.operators[pool[rng.integers(len(pool))]]

    def terminal(self, rng: np.random.Generator, typ: str) -> Node:
        if typ == BOOL:
            v = self.random_var(rng, BOOL)
            if v is not None and rng.random() < 0.5:
                return Node.var(v)
            q = REGISTRY["cs_top"].params["q"]
            return Node.op("cs_top", Node.var(self.random_var(rng, NUM)), q=q[rng.integers(len(q))])
        if rng.random() < self.p_const:
            return Node.const(self.random_const(rng))
        return Node.var(self.random_var(rng, NUM))

    def random_tree(self, rng: np.random.Generator, depth: int, method: str = "grow", typ: str = NUM) -> Node:
        if depth <= 1:
            return self.terminal(rng, typ)
        p_term = 0.0 if method == "full" else 0.3
        if typ == NUM and rng.random() < p_term:
            return self.terminal(rng, typ)
        op = self.random_op(rng, typ, depth)
        if op is None:
            return self.terminal(rng, typ)
        kids = [self.random_tree(rng, depth - 1, method, t) for t in op.arg_types]
        return Node("op", op.name, kids, None, self.random_params(rng, op))

    def random_expression(self, rng: np.random.Generator, method: str = "ramped", depth: int | None = None,
                          max_tries: int = 50) -> Expression:
        for _ in range(max_tries):
            d = depth or int(rng.integers(self.init_min_depth, self.init_max_depth + 1))
            m = method
            if method == "ramped":
                m = "full" if rng.random() < 0.5 else "grow"
            root = self.random_tree(rng, d, m)
            e = Expression(root, int(self.horizons[rng.integers(len(self.horizons))]))
            if self.validate(e)[0]:
                return e
        # a single variable is always valid
        return Expression(Node.var(self.random_var(rng, NUM)), int(self.horizons[0]))

    # ------------------------------------------------------------------ validation
    def validate(self, e: Expression) -> tuple[bool, str]:
        r = e.root
        if e.horizon not in self.horizons:
            return False, f"horizon {e.horizon} not allowed"
        if r.type(self.var_types) != NUM:
            return False, "root must be numeric"
        if not r.variables():
            return False, "expression uses no variables"
        if r.depth() > self.max_depth:
            return False, f"depth {r.depth()} > {self.max_depth}"
        if r.size() > self.max_nodes:
            return False, f"size {r.size()} > {self.max_nodes}"
        for _, n in r.walk():
            if n.kind == "var":
                if n.name not in self.var_types:
                    return False, f"unknown variable {n.name}"
            elif n.kind == "const":
                if n.value is None or not np.isfinite(n.value):
                    return False, "invalid constant"
            else:
                op = self.operators.get(n.name)
                if op is None:
                    return False, f"operator {n.name} not enabled"
                if len(n.children) != op.arity:
                    return False, f"{n.name}: wrong arity"
                for c, t in zip(n.children, op.arg_types):
                    if c.type(self.var_types) != t:
                        return False, f"{n.name}: argument type mismatch"
                for k, choices in op.params.items():
                    if n.params.get(k) not in choices:
                        return False, f"{n.name}: illegal parameter {k}={n.params.get(k)}"
                if all(c.kind == "const" for c in n.children):
                    return False, f"{n.name}: constant-only subtree"
        return True, ""
