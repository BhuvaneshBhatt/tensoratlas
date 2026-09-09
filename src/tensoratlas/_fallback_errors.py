"""Expected failures at symbolic fallback boundaries."""

from __future__ import annotations

from sympy.polys.polyerrors import BasePolynomialError

SYMBOLIC_FALLBACK_ERRORS = (
    TypeError,
    ValueError,
    AttributeError,
    LookupError,
    ArithmeticError,
    ImportError,
    NotImplementedError,
    RuntimeError,
    BasePolynomialError,
)

__all__ = ["SYMBOLIC_FALLBACK_ERRORS"]
