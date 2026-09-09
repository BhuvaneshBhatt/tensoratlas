"""Exact public-input normalization for algebraic tensor geometry."""

from __future__ import annotations

from numbers import Integral

import sympy as sp


def exact_integer(value, *, name: str, minimum: int | None = None) -> int:
    """Return a concrete exact integer without lossy numeric coercion."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an exact integer")
    if isinstance(value, Integral):
        result = int(value)
    elif isinstance(value, sp.Integer):
        result = int(value)
    else:
        raise TypeError(f"{name} must be an exact integer")
    if minimum is not None and result < minimum:
        relation = "nonnegative" if minimum == 0 else f"at least {minimum}"
        raise ValueError(f"{name} must be {relation}")
    return result


def exact_shape(shape, *, minimum_axes: int = 1) -> tuple[int, ...]:
    dims = tuple(exact_integer(dim, name="tensor dimension", minimum=1) for dim in shape)
    if len(dims) < minimum_axes:
        raise ValueError(f"tensor shape requires at least {minimum_axes} axes")
    return dims


def exact_axes(axes, *, name: str) -> tuple[int, ...]:
    return tuple(exact_integer(axis, name=name, minimum=0) for axis in axes)


def choice(value, *, name: str, allowed: tuple[str, ...]) -> str:
    """Return a validated string choice."""
    if not isinstance(value, str) or value not in allowed:
        options = ", ".join(repr(item) for item in allowed)
        raise ValueError(f"{name} must be one of {options}")
    return value
