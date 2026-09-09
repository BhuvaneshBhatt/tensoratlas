"""Realization boundary validation."""

from __future__ import annotations

from typing import Any

from .adapters import RealizationMap


def require_realization(
    obj: Any, operation: str = "operation", *, kind: type[RealizationMap] | None = None
) -> RealizationMap:
    if not isinstance(obj, RealizationMap):
        raise TypeError(f"{operation} requires RealizationMap")
    if kind is not None and not isinstance(obj, kind):
        raise TypeError(f"{operation} requires {kind.__name__}")
    return obj
