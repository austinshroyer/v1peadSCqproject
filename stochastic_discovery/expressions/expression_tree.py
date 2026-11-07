"""Expression trees: representation, canonical form, serialisation and metrics.

A candidate signal is an ``Expression`` = typed tree + a forward-return
horizon gene (5/10/20/40/60 sessions). Trees are plain data (no code objects),
serialise to a canonical S-expression string and to JSON, and are rebuilt
exactly from either – so every stored candidate can be reconstructed and
re-evaluated.

S-expression grammar::

    expr   := NUMBER | VARIABLE | "(" OPNAME [":" k=v ("," k=v)*] expr* ")"

Commutative operators sort their children in the canonical form, so
``(add a b)`` and ``(add b a)`` hash identically.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Iterator

from stochastic_discovery.expressions.operators import BOOL, NUM, REGISTRY


def _fmt_num(v: float) -> str:
    s = f"{float(v):.4g}"
    return s if ("." in s or "e" in s or "inf" in s or "nan" in s) else s + ".0"


def _fmt_param(v) -> str:
    return str(int(v)) if float(v).is_integer() and abs(v) >= 1 else f"{float(v):g}"


@dataclass
class Node:
    kind: str  # "var" | "const" | "op"
    name: str = ""
    children: list["Node"] = field(default_factory=list)
    value: float | None = None
    params: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- constructors
    @staticmethod
    def var(name: str) -> "Node":
        return Node("var", name)

    @staticmethod
    def const(v: float) -> "Node":
        return Node("const", "", [], float(v))

    @staticmethod
    def op(name: str, *children: "Node", **params) -> "Node":
        return Node("op", name, list(children), None, dict(params))

    def copy(self) -> "Node":
        return Node(self.kind, self.name, [c.copy() for c in self.children], self.value, dict(self.params))

    # ---------------------------------------------------------------- typing
    def type(self, var_types: dict[str, str] | None = None) -> str:
        if self.kind == "const":
            return NUM
        if self.kind == "var":
            return (var_types or {}).get(self.name, NUM)
        return REGISTRY[self.name].ret

    # ---------------------------------------------------------------- traversal
    def walk(self, path: tuple = ()) -> Iterator[tuple[tuple, "Node"]]:
        yield path, self
        for i, c in enumerate(self.children):
            yield from c.walk(path + (i,))

    def get(self, path: tuple) -> "Node":
        n = self
        for i in path:
            n = n.children[i]
        return n

    def replace(self, path: tuple, new: "Node") -> "Node":
        """Return a copy with the subtree at ``path`` replaced."""
        if not path:
            return new.copy()
        root = self.copy()
        parent = root.get(path[:-1])
        parent.children[path[-1]] = new.copy()
        return root

    # ---------------------------------------------------------------- metrics
    def size(self) -> int:
        return 1 + sum(c.size() for c in self.children)

    def depth(self) -> int:
        return 1 + (max(c.depth() for c in self.children) if self.children else 0)

    def variables(self) -> set[str]:
        return {n.name for _, n in self.walk() if n.kind == "var"}

    def operators(self) -> list[str]:
        return [n.name for _, n in self.walk() if n.kind == "op"]

    def n_conditionals(self) -> int:
        return sum(1 for o in self.operators() if REGISTRY[o].category == "conditional")

    def n_constants(self) -> int:
        return sum(1 for _, n in self.walk() if n.kind == "const")

    # ---------------------------------------------------------------- serialisation
    def sexpr(self) -> str:
        """Canonical S-expression (commutative children sorted)."""
        if self.kind == "const":
            return _fmt_num(self.value)
        if self.kind == "var":
            return self.name
        kids = [c.sexpr() for c in self.children]
        if REGISTRY[self.name].commutative:
            kids.sort()
        head = self.name
        if self.params:
            head += ":" + ",".join(f"{k}={_fmt_param(v)}" for k, v in sorted(self.params.items()))
        return "(" + " ".join([head] + kids) + ")"

    def infix(self) -> str:
        if self.kind == "const":
            return f"{self.value:.3g}"
        if self.kind == "var":
            return self.name
        op = REGISTRY[self.name]
        args = {k: c.infix() for k, c in zip("abc", self.children)}
        return op.fmt.format(**args, **{k: _fmt_param(v) for k, v in self.params.items()})

    def to_dict(self) -> dict:
        d: dict = {"k": self.kind}
        if self.kind == "const":
            d["v"] = self.value
        else:
            d["n"] = self.name
        if self.params:
            d["p"] = self.params
        if self.children:
            d["c"] = [c.to_dict() for c in self.children]
        return d

    @staticmethod
    def from_dict(d: dict) -> "Node":
        return Node(d["k"], d.get("n", ""), [Node.from_dict(c) for c in d.get("c", [])], d.get("v"),
                    dict(d.get("p", {})))


@dataclass
class Expression:
    root: Node
    horizon: int = 20

    def copy(self) -> "Expression":
        return Expression(self.root.copy(), self.horizon)

    def sexpr(self) -> str:
        return self.root.sexpr()

    def key(self) -> str:
        return f"{self.root.sexpr()}@{self.horizon}"

    def hash(self) -> str:
        return hashlib.sha256(self.key().encode()).hexdigest()[:20]

    def formula(self) -> str:
        return self.root.infix()

    def to_json(self) -> str:
        return json.dumps({"tree": self.root.to_dict(), "horizon": self.horizon}, sort_keys=True)

    @staticmethod
    def from_json(s: str) -> "Expression":
        d = json.loads(s)
        return Expression(Node.from_dict(d["tree"]), int(d["horizon"]))

    def complexity(self) -> float:
        """Complexity score (lower is simpler): nodes + ½·depth + 2·conditionals + ½·distinct variables."""
        r = self.root
        return float(r.size() + 0.5 * r.depth() + 2 * r.n_conditionals() + 0.5 * len(r.variables()))

    def summary(self) -> dict:
        r = self.root
        return {"n_nodes": r.size(), "depth": r.depth(), "n_variables": len(r.variables()),
                "n_conditionals": r.n_conditionals(), "n_constants": r.n_constants(),
                "complexity": self.complexity()}


__all__ = ["Node", "Expression", "NUM", "BOOL"]
