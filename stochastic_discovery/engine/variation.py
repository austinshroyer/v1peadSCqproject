"""Mutation and subtree crossover (type-safe, constraint-checked).

Mutation operators
------------------
variable          replace a variable by another of the same type (50 % same category)
operator          replace an operator by another with the same signature
constant          perturb a constant (or redraw it)
window            change a window / lag / quantile / power parameter, or move a
                  variable to another window of its family (ret_20d → ret_60d)
insert            wrap a numeric subtree in a new unary transformation
hoist             remove a branch: replace a node by one of its same-typed children
conditional       introduce a conditional: filter(x, cond) or if cond then x else y
subtree           replace a subtree by a fresh random one
depth             grow a terminal into a small subtree, or shrink a deep subtree
horizon           change the forward-return horizon gene

Crossover exchanges two type-compatible subtrees (Koza: internal nodes chosen
90 % of the time). Offspring that violate depth/size/type constraints are
rejected and the operator retried; after ``max_tries`` the parent is cloned
and the attempt is reported as failed.
"""
from __future__ import annotations

import numpy as np

from stochastic_discovery.expressions.expression_tree import Expression, Node
from stochastic_discovery.expressions.grammar import Grammar
from stochastic_discovery.expressions.operators import BOOL, NUM, REGISTRY
from stochastic_discovery.expressions.simplifier import simplify

MUTATIONS = ("variable", "operator", "constant", "window", "insert", "hoist", "conditional", "subtree", "depth",
             "horizon")


def _pick(rng, items):
    return items[rng.integers(len(items))]


def _nodes(e: Expression, pred) -> list[tuple[tuple, Node]]:
    return [(p, n) for p, n in e.root.walk() if pred(n)]


def _mut_variable(g: Grammar, e: Expression, rng) -> Expression | None:
    nodes = _nodes(e, lambda n: n.kind == "var")
    if not nodes:
        return None
    p, n = _pick(rng, nodes)
    t = g.var_types[n.name]
    if rng.random() < 0.5:
        cat = g.var_category.get(n.name)
        pool = [v for v, tt in g.var_types.items() if tt == t and g.var_category.get(v) == cat and v != n.name]
        new = _pick(rng, pool) if pool else g.random_var(rng, t, exclude=n.name)
    else:
        new = g.random_var(rng, t, exclude=n.name)
    return Expression(e.root.replace(p, Node.var(new)), e.horizon) if new else None


def _mut_operator(g: Grammar, e: Expression, rng) -> Expression | None:
    nodes = _nodes(e, lambda n: n.kind == "op")
    if not nodes:
        return None
    p, n = _pick(rng, nodes)
    op = REGISTRY[n.name]
    alts = [o for k, o in g.operators.items() if k != n.name and o.arg_types == op.arg_types and o.ret == op.ret]
    if not alts:
        return None
    o = _pick(rng, alts)
    new = Node("op", o.name, [c.copy() for c in n.children], None, g.random_params(rng, o))
    return Expression(e.root.replace(p, new), e.horizon)


def _mut_constant(g: Grammar, e: Expression, rng) -> Expression | None:
    nodes = _nodes(e, lambda n: n.kind == "const")
    if not nodes:
        return None
    p, n = _pick(rng, nodes)
    v = g.random_const(rng) if rng.random() < 0.3 else round(n.value * (1 + rng.normal(0, 0.3)) + rng.normal(0, 0.1), 3)
    return Expression(e.root.replace(p, Node.const(v)), e.horizon)


def _mut_window(g: Grammar, e: Expression, rng) -> Expression | None:
    nodes = _nodes(e, lambda n: (n.kind == "op" and n.params) or (n.kind == "var" and len(g.families.get(n.name, [])) > 1))
    if not nodes:
        return None
    p, n = _pick(rng, nodes)
    if n.kind == "var":
        pool = [v for v in g.families[n.name] if v != n.name]
        return Expression(e.root.replace(p, Node.var(_pick(rng, pool))), e.horizon)
    op = REGISTRY[n.name]
    k = _pick(rng, list(op.params))
    choices = [c for c in op.params[k] if c != n.params.get(k)]
    if not choices:
        return None
    new = n.copy()
    new.params[k] = _pick(rng, choices)
    return Expression(e.root.replace(p, new), e.horizon)


def _unary_num_ops(g: Grammar) -> list[str]:
    return [k for k, o in g.operators.items() if o.arg_types == (NUM,) and o.ret == NUM]


def _mut_insert(g: Grammar, e: Expression, rng) -> Expression | None:
    nodes = _nodes(e, lambda n: n.type(g.var_types) == NUM)
    ops = _unary_num_ops(g)
    if not nodes or not ops:
        return None
    p, n = _pick(rng, nodes)
    o = g.operators[_pick(rng, ops)]
    return Expression(e.root.replace(p, Node("op", o.name, [n.copy()], None, g.random_params(rng, o))), e.horizon)


def _mut_hoist(g: Grammar, e: Expression, rng) -> Expression | None:
    nodes = [(p, n) for p, n in _nodes(e, lambda n: n.kind == "op")
             if any(c.type(g.var_types) == n.type(g.var_types) for c in n.children)]
    if not nodes:
        return None
    p, n = _pick(rng, nodes)
    kids = [c for c in n.children if c.type(g.var_types) == n.type(g.var_types)]
    return Expression(e.root.replace(p, _pick(rng, kids)), e.horizon)


def _mut_conditional(g: Grammar, e: Expression, rng) -> Expression | None:
    nodes = _nodes(e, lambda n: n.type(g.var_types) == NUM)
    if not nodes or not any(o in g.operators for o in ("filter", "ifelse")):
        return None
    p, n = _pick(rng, nodes)
    cond = g.random_tree(rng, 2, "grow", BOOL)
    if "ifelse" in g.operators and (rng.random() < 0.5 or "filter" not in g.operators):
        alt = g.random_tree(rng, 2, "grow", NUM) if rng.random() < 0.5 else Node.const(0.0)
        new = Node.op("ifelse", cond, n.copy(), alt)
    else:
        new = Node.op("filter", n.copy(), cond)
    return Expression(e.root.replace(p, new), e.horizon)


def _mut_subtree(g: Grammar, e: Expression, rng) -> Expression | None:
    p, n = _pick(rng, list(e.root.walk()))
    new = g.random_tree(rng, int(rng.integers(1, 4)), "grow", n.type(g.var_types))
    return Expression(e.root.replace(p, new), e.horizon)


def _mut_depth(g: Grammar, e: Expression, rng) -> Expression | None:
    if rng.random() < 0.5:  # grow a terminal
        nodes = _nodes(e, lambda n: n.kind != "op")
        if not nodes:
            return None
        p, n = _pick(rng, nodes)
        return Expression(e.root.replace(p, g.random_tree(rng, 2, "full", n.type(g.var_types))), e.horizon)
    deep = [(p, n) for p, n in _nodes(e, lambda n: n.kind == "op") if n.depth() >= 3]
    if not deep:
        return None
    p, n = _pick(rng, deep)
    sub = [(q, m) for q, m in n.walk() if q and m.type(g.var_types) == n.type(g.var_types) and m.depth() < n.depth() - 1]
    if not sub:
        return None
    return Expression(e.root.replace(p, _pick(rng, sub)[1]), e.horizon)


def _mut_horizon(g: Grammar, e: Expression, rng) -> Expression | None:
    alts = [h for h in g.horizons if h != e.horizon]
    return Expression(e.root.copy(), int(_pick(rng, alts))) if alts else None


_MUT = {"variable": _mut_variable, "operator": _mut_operator, "constant": _mut_constant, "window": _mut_window,
        "insert": _mut_insert, "hoist": _mut_hoist, "conditional": _mut_conditional, "subtree": _mut_subtree,
        "depth": _mut_depth, "horizon": _mut_horizon}


def mutate(g: Grammar, e: Expression, rng: np.random.Generator, weights: dict[str, float] | None = None,
           max_tries: int = 12) -> tuple[Expression, str, bool]:
    """Returns (child, mutation_type, success)."""
    names = list(MUTATIONS)
    w = np.array([(weights or {}).get(k, 1.0) for k in names], dtype=float)
    w = w / w.sum()
    for _ in range(max_tries):
        kind = names[rng.choice(len(names), p=w)]
        child = _MUT[kind](g, e, rng)
        if child is None:
            continue
        child = simplify(child)
        if g.validate(child)[0] and child.key() != e.key():
            return child, kind, True
    return e.copy(), "clone", False


def crossover(g: Grammar, a: Expression, b: Expression, rng: np.random.Generator,
              max_tries: int = 12) -> tuple[Expression, Expression, str, bool]:
    for _ in range(max_tries):
        an = list(a.root.walk())
        internal = [x for x in an if x[1].kind == "op"]
        pa, na = _pick(rng, internal) if internal and rng.random() < 0.9 else _pick(rng, an)
        t = na.type(g.var_types)
        bn = [x for x in b.root.walk() if x[1].type(g.var_types) == t]
        if not bn:
            continue
        b_int = [x for x in bn if x[1].kind == "op"]
        pb, nb = _pick(rng, b_int) if b_int and rng.random() < 0.9 else _pick(rng, bn)
        c1 = simplify(Expression(a.root.replace(pa, nb), a.horizon))
        c2 = simplify(Expression(b.root.replace(pb, na), b.horizon))
        ok1, ok2 = g.validate(c1)[0], g.validate(c2)[0]
        if ok1 or ok2:
            detail = f"A{list(pa)} ⇄ B{list(pb)} ({t})"
            return (c1 if ok1 else a.copy()), (c2 if ok2 else b.copy()), detail, True
    return a.copy(), b.copy(), "failed", False
