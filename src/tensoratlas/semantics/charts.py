"""Semantic declarations for coordinate charts.

These objects describe coordinate systems without carrying metric components or
numerical integration behavior.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True, slots=True)
class ChartSpec:
    """Coordinate-system declaration independent of a component realization.

    Parameters
    ----------
    name:
        Human-readable chart name.
    dimension:
        Number of chart coordinates.
    coordinate_names:
        Coordinate labels in chart order.
    manifold:
        Optional semantic manifold declaration.
    metadata:
        Descriptive metadata that does not contain metric or tensor components.
    """

    name: str
    dimension: int
    coordinate_names: tuple[str, ...]
    manifold: object | None = None
    metadata: Mapping[str, object] = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self) -> None:
        if self.dimension <= 0:
            raise ValueError("dimension must be positive")
        if len(self.coordinate_names) != self.dimension:
            raise ValueError("coordinate_names length must equal dimension")
        if len(set(self.coordinate_names)) != len(self.coordinate_names):
            raise ValueError("coordinate names must be unique")
        object.__setattr__(self, "coordinate_names", tuple(self.coordinate_names))
        object.__setattr__(self, "metadata", dict(self.metadata))


def chart_spec(chart: object) -> ChartSpec:
    """Return the semantic declaration corresponding to a realized chart."""
    names = tuple(getattr(chart, "coordinate_names"))
    return ChartSpec(
        name=str(getattr(chart, "chart_name")),
        dimension=int(getattr(chart, "dimension")),
        coordinate_names=names,
        metadata={"metric_name": str(getattr(chart, "metric_name", ""))},
    )


__all__ = ["ChartSpec", "chart_spec"]
