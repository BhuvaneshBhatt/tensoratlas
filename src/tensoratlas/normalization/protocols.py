"""Normalization boundary protocols."""

from __future__ import annotations

from typing import Any


def require_normalizable(obj: Any, operation: str = "normalization") -> Any:
    if obj is None:
        raise TypeError(f"{operation} requires an expression")
    return obj
