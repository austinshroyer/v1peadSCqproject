"""Parse canonical S-expressions back into trees (no eval, no Python code execution)."""
from __future__ import annotations

import re

from stochastic_discovery.expressions.expression_tree import Expression, Node
from stochastic_discovery.expressions.operators import REGISTRY

_TOKEN = re.compile(r"\(|\)|[^\s()]+")
_NUM = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")
_VAR = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class ParseError(ValueError):
    pass


def parse(text: str) -> Node:
    toks = _TOKEN.findall(text)
    pos = 0

    def read() -> Node:
        nonlocal pos
        if pos >= len(toks):
            raise ParseError("unexpected end of expression")
        t = toks[pos]
        pos += 1
        if t == "(":
            if pos >= len(toks):
                raise ParseError("missing operator")
            head = toks[pos]
            pos += 1
            name, _, ptxt = head.partition(":")
            if name not in REGISTRY:
                raise ParseError(f"unknown operator '{name}'")
            params = {}
            if ptxt:
                for kv in ptxt.split(","):
                    k, _, v = kv.partition("=")
                    if k not in REGISTRY[name].params:
                        raise ParseError(f"operator '{name}' has no parameter '{k}'")
                    fv = float(v)
                    params[k] = int(fv) if fv.is_integer() and k in ("w", "k") else fv
            kids = []
            while pos < len(toks) and toks[pos] != ")":
                kids.append(read())
            if pos >= len(toks):
                raise ParseError("missing ')'")
            pos += 1
            if len(kids) != REGISTRY[name].arity:
                raise ParseError(f"'{name}' expects {REGISTRY[name].arity} arguments, got {len(kids)}")
            return Node("op", name, kids, None, params)
        if t == ")":
            raise ParseError("unexpected ')'")
        if _NUM.match(t):
            return Node.const(float(t))
        if _VAR.match(t):
            return Node.var(t)
        raise ParseError(f"invalid token '{t}'")

    node = read()
    if pos != len(toks):
        raise ParseError("trailing tokens after expression")
    return node


def parse_expression(text: str, horizon: int | None = None) -> Expression:
    """Accepts ``sexpr`` or ``sexpr@horizon``."""
    body, _, h = text.strip().rpartition("@") if "@" in text else (text.strip(), "", "")
    return Expression(parse(body), int(h) if h else int(horizon or 20))
