"""Safe algebraic simplification and equivalence keys.

``simplify`` applies only rewrites that preserve values wherever the original
is defined (identities may *extend* the domain, e.g. ``x − x → 0`` is 0 even
where x is missing; such differences only affect coverage, never values):

* constant folding of element-wise subtrees
* x+0, x−0, x·1, x/1 → x;  x − x → 0
* −(−x) → x;  |−x| → |x|;  ||x|| → |x|;  |x²| → x²;  sign(sign x) → sign x
* NOT NOT b → b;  if c then x else x → x
* lag(lag(x, a), b) → lag(x, a+b) when a+b is a legal lag
* cov(x, const) → 0

``rank_key`` additionally strips strictly monotone transforms at the ROOT
(signed log/sqrt/power, tanh, sigmoid, exp, negation, +const, ×const). The
evaluation metric is a cross-sectional rank correlation whose sign is learned,
so such candidates are behaviourally identical; they are treated as duplicates
and never re-evaluated.
"""
from __future__ import annotations

import numpy as np

from stochastic_discovery.expressions.expression_tree import Expression, Node
from stochastic_discovery.expressions.operators import LAGS, REGISTRY, apply

ELEMENTWISE = {"arithmetic", "nonlinear"}
MONOTONE_ROOT = {"slog", "ssqrt", "pow", "tanh", "sigmoid", "bexp", "neg"}


def _is_const(n: Node, v: float | None = None) -> bool:
    return n.kind == "const" and (v is None or n.value == v)


def _simp(n: Node) -> Node:
    if n.kind != "op":
        return n
    kids = [_simp(c) for c in n.children]
    n = Node("op", n.name, kids, None, dict(n.params))
    op = REGISTRY[n.name]
    # constant folding
    if op.category in ELEMENTWISE and all(_is_const(c) for c in kids):
        v = apply(op, None, [np.array([c.value]) for c in kids], n.params)[0]
        return Node.const(float(v)) if np.isfinite(v) else n
    a = kids[0] if kids else None
    b = kids[1] if len(kids) > 1 else None
    nm = n.name
    if nm == "add":
        if _is_const(b, 0.0):
            return a
        if _is_const(a, 0.0):
            return b
    if nm == "sub":
        if _is_const(b, 0.0):
            return a
        if a.sexpr() == b.sexpr():
            return Node.const(0.0)
    if nm == "mul":
        if _is_const(b, 1.0):
            return a
        if _is_const(a, 1.0):
            return b
    if nm == "div" and _is_const(b, 1.0):
        return a
    if nm == "neg" and a.kind == "op" and a.name == "neg":
        return a.children[0]
    if nm == "abs" and a.kind == "op":
        if a.name == "neg":
            return Node.op("abs", a.children[0])
        if a.name in ("abs", "square"):
            return a
    if nm == "sign" and a.kind == "op" and a.name == "sign":
        return a
    if nm == "not" and a.kind == "op" and a.name == "not":
        return a.children[0]
    if nm == "ifelse" and kids[1].sexpr() == kids[2].sexpr():
        return kids[1]
    if nm == "ts_cov" and any(_is_const(c) for c in kids):
        return Node.const(0.0)  # covariance with a constant is identically zero
    if nm == "lag" and a.kind == "op" and a.name == "lag":
        k = int(n.params["k"]) + int(a.params["k"])
        if k in LAGS:
            return Node.op("lag", a.children[0], k=k)
    return n


def simplify(e: Expression) -> Expression:
    prev = None
    root = e.root
    for _ in range(5):  # rewrite to a fixed point
        root = _simp(root)
        s = root.sexpr()
        if s == prev:
            break
        prev = s
    return Expression(root, e.horizon)


def strip_monotone_root(n: Node) -> Node:
    while n.kind == "op":
        if n.name in MONOTONE_ROOT:
            n = n.children[0]
        elif n.name in ("add", "sub") and any(_is_const(c) for c in n.children):
            n = next(c for c in n.children if not _is_const(c))
        elif n.name in ("mul", "div") and _is_const(n.children[1]) and n.children[1].value != 0:
            n = n.children[0]
        elif n.name == "mul" and _is_const(n.children[0]) and n.children[0].value != 0:
            n = n.children[1]
        else:
            break
    return n


def rank_key(e: Expression) -> str:
    """Key under which rank-equivalent candidates collide (same horizon required)."""
    return f"{strip_monotone_root(simplify(e).root).sexpr()}@{e.horizon}"
