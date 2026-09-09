"""Coordinate realization adapters for the authoritative relativity curvature engine."""

from __future__ import annotations

from typing import Any, Iterable

from tensoratlas.relativity.curvature import christoffel_symbols, ricci_tensor, riemann_tensor, scalar_curvature

from .adapters import CoordinateRealization


def realize_christoffel(
    metric: Any, coordinates: Iterable[Any], *, semantic_object: Any = "LeviCivitaConnection"
) -> CoordinateRealization:
    coords = tuple(coordinates)
    value = christoffel_symbols(metric, coords)
    return CoordinateRealization(
        semantic_object,
        components=value,
        coordinates=coords,
        metric=metric,
        variance=(1, -1, -1),
        metadata={"backend": "sympy", "operator": "christoffel", "rank": 3},
    )


def realize_riemann(
    metric: Any, coordinates: Iterable[Any], *, semantic_object: Any = "RiemannCurvature"
) -> CoordinateRealization:
    coords = tuple(coordinates)
    value = riemann_tensor(metric, coords)
    return CoordinateRealization(
        semantic_object,
        components=value,
        coordinates=coords,
        metric=metric,
        variance=(1, -1, -1, -1),
        metadata={"backend": "sympy", "operator": "riemann", "rank": 4},
    )


def realize_ricci(
    metric: Any, coordinates: Iterable[Any], *, semantic_object: Any = "RicciCurvature"
) -> CoordinateRealization:
    coords = tuple(coordinates)
    value = ricci_tensor(metric, coords)
    return CoordinateRealization(
        semantic_object,
        components=value,
        coordinates=coords,
        metric=metric,
        variance=(-1, -1),
        metadata={"backend": "sympy", "operator": "ricci", "rank": 2},
    )


def realize_scalar_curvature(
    metric: Any, coordinates: Iterable[Any], *, semantic_object: Any = "ScalarCurvature"
) -> CoordinateRealization:
    coords = tuple(coordinates)
    value = scalar_curvature(metric, coords)
    return CoordinateRealization(
        semantic_object,
        components=value,
        coordinates=coords,
        metric=metric,
        variance=(),
        metadata={"backend": "sympy", "operator": "scalar_curvature", "rank": 0, "shape": ()},
    )
