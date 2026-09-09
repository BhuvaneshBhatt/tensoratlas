"""Normalization facade for connection/curvature semantic identities."""

from __future__ import annotations

from typing import Any

from tensoratlas.connection_curvature import canonicalize_geometry_ir, reduce_connection_curvature_identities
from tensoratlas.normalization.expressions import NormalizedExpression


def normalize_geometry(expression: Any, registry: Any) -> NormalizedExpression:
    report = canonicalize_geometry_ir(expression, registry)
    result = getattr(report, "normalized", getattr(report, "expression", report))
    return NormalizedExpression(result, normal_form="connection_curvature", provenance=("canonicalize_geometry_ir",))


__all__ = ["canonicalize_geometry_ir", "reduce_connection_curvature_identities", "normalize_geometry"]
