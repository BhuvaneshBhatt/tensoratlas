"""Typed adapters between semantic objects and concrete realizations."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace

from tensoratlas.layers import LayerKind


def _shape(value: object) -> tuple[int, ...] | None:
    shape = getattr(value, "shape", None)
    if shape is not None:
        try:
            return tuple(int(item) for item in shape)
        except (TypeError, ValueError):
            return None
    if isinstance(value, (tuple, list)):
        dims: list[int] = []
        current: object = value
        while isinstance(current, (tuple, list)):
            dims.append(len(current))
            if not current:
                break
            current = current[0]
        return tuple(dims)
    return None


@dataclass(frozen=True, slots=True)
class RealizationMetadata(Mapping[str, object]):
    """Validated metadata shared by all realization adapters.

    Stable fields are represented explicitly. Additional backend-specific values
    are retained in ``extras`` so callers can extend metadata without weakening
    validation of the common contract.
    """

    backend: str | None = None
    rank: int | None = None
    shape: tuple[int, ...] | None = None
    basis: object | None = None
    frame: object | None = None
    chart: object | None = None
    extras: Mapping[str, object] = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self) -> None:
        if self.rank is not None and self.rank < 0:
            raise ValueError("rank must be nonnegative")
        if self.shape is not None:
            shape = tuple(int(item) for item in self.shape)
            if any(item < 0 for item in shape):
                raise ValueError("shape dimensions must be nonnegative")
            object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "extras", dict(self.extras))

    @classmethod
    def from_mapping(cls, value: Mapping[str, object] | None) -> "RealizationMetadata":
        """Build validated metadata from a mapping."""
        if isinstance(value, cls):
            return value
        data = dict(value or {})
        known = {name: data.pop(name, None) for name in ("backend", "rank", "shape", "basis", "frame", "chart")}
        rank = known["rank"]
        if rank is not None:
            rank = int(rank)
        shape = known["shape"]
        if shape is not None:
            shape = tuple(int(item) for item in shape)
        backend = known["backend"]
        return cls(
            backend=None if backend is None else str(backend),
            rank=rank,
            shape=shape,
            basis=known["basis"],
            frame=known["frame"],
            chart=known["chart"],
            extras=data,
        )

    def _items(self) -> dict[str, object]:
        data = dict(self.extras)
        for name in ("backend", "rank", "shape", "basis", "frame", "chart"):
            value = getattr(self, name)
            if value is not None:
                data[name] = value
        return data

    def __getitem__(self, key: str) -> object:
        return self._items()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._items())

    def __len__(self) -> int:
        return len(self._items())


@dataclass(frozen=True, slots=True)
class RealizationMap:
    """Map a semantic object to a concrete representation or backend target."""

    semantic_object: object
    target: object | None = None
    assumptions: Mapping[str, object] = field(default_factory=dict, compare=False, hash=False)
    metadata: RealizationMetadata | Mapping[str, object] = field(
        default_factory=RealizationMetadata, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "assumptions", dict(self.assumptions))
        object.__setattr__(self, "metadata", RealizationMetadata.from_mapping(self.metadata))

    @property
    def layer(self) -> LayerKind:
        return LayerKind.REALIZED

    @property
    def kind(self) -> str:
        return type(self).__name__.removesuffix("Realization").lower() or "realization"

    @property
    def backend(self) -> str | None:
        return self.metadata.backend

    @property
    def rank(self) -> int | None:
        if self.metadata.rank is not None:
            return self.metadata.rank
        variance = getattr(self, "variance", None)
        return None if variance is None else len(variance)

    @property
    def component_shape(self) -> tuple[int, ...] | None:
        if self.metadata.shape is not None:
            return self.metadata.shape
        return _shape(getattr(self, "components", getattr(self, "matrix", None)))

    def standardized_metadata(self) -> dict[str, object]:
        """Return the common metadata schema with inferred values filled in."""
        data = dict(self.metadata)
        if self.backend is not None:
            data.setdefault("backend", self.backend)
        if self.rank is not None:
            data.setdefault("rank", self.rank)
        if self.component_shape is not None:
            data.setdefault("shape", self.component_shape)
        for name in ("variance", "basis", "frame", "chart"):
            value = getattr(self, name, None)
            if value is not None:
                data.setdefault(name, value)
        return data

    def with_metadata(self, **metadata: object) -> "RealizationMap":
        data = dict(self.metadata)
        data.update(metadata)
        return replace(self, metadata=RealizationMetadata.from_mapping(data))


@dataclass(frozen=True, slots=True)
class ComponentRealization(RealizationMap):
    components: object = None
    basis: object | None = None
    variance: tuple[object, ...] | None = None

    def __post_init__(self) -> None:
        RealizationMap.__post_init__(self)
        if self.components is None:
            raise ValueError("ComponentRealization requires components")
        if self.variance is not None:
            object.__setattr__(self, "variance", tuple(self.variance))


@dataclass(frozen=True, slots=True)
class FrameRealization(ComponentRealization):
    frame: object | None = None

    def __post_init__(self) -> None:
        ComponentRealization.__post_init__(self)
        if self.frame is None and self.basis is None:
            raise ValueError("FrameRealization requires frame or basis")


@dataclass(frozen=True, slots=True)
class CoordinateRealization(ComponentRealization):
    chart: object | None = None
    coordinates: tuple[object, ...] | None = None
    metric: object | None = None

    def __post_init__(self) -> None:
        ComponentRealization.__post_init__(self)
        if self.coordinates is not None:
            object.__setattr__(self, "coordinates", tuple(self.coordinates))
        if self.chart is None and self.coordinates is None:
            raise ValueError("CoordinateRealization requires chart or coordinates")


@dataclass(frozen=True, slots=True)
class MatrixRealization(RealizationMap):
    matrix: object = None
    row_basis: object | None = None
    col_basis: object | None = None

    def __post_init__(self) -> None:
        RealizationMap.__post_init__(self)
        if self.matrix is None:
            raise ValueError("MatrixRealization requires matrix")


def realize_components(
    semantic_object: object,
    components: object,
    *,
    basis: object = None,
    variance: object = None,
    metadata: Mapping[str, object] | None = None,
    assumptions: Mapping[str, object] | None = None,
) -> ComponentRealization:
    return ComponentRealization(
        semantic_object,
        target=basis,
        components=components,
        basis=basis,
        variance=variance,
        metadata=metadata or {},
        assumptions=assumptions or {},
    )


def realize_in_frame(
    semantic_object: object,
    components: object,
    *,
    frame: object,
    basis: object = None,
    variance: object = None,
    metadata: Mapping[str, object] | None = None,
    assumptions: Mapping[str, object] | None = None,
) -> FrameRealization:
    return FrameRealization(
        semantic_object,
        target=frame,
        components=components,
        frame=frame,
        basis=basis,
        variance=variance,
        metadata=metadata or {},
        assumptions=assumptions or {},
    )


def realize_in_coordinates(
    semantic_object: object,
    components: object,
    *,
    chart: object = None,
    coordinates: object = None,
    metric: object = None,
    variance: object = None,
    metadata: Mapping[str, object] | None = None,
    assumptions: Mapping[str, object] | None = None,
) -> CoordinateRealization:
    coords = None if coordinates is None else tuple(coordinates)
    return CoordinateRealization(
        semantic_object,
        target=chart or coords,
        components=components,
        chart=chart,
        coordinates=coords,
        metric=metric,
        variance=variance,
        metadata=metadata or {},
        assumptions=assumptions or {},
    )


def realize_matrix(
    semantic_object: object,
    matrix: object,
    *,
    row_basis: object = None,
    col_basis: object = None,
    metadata: Mapping[str, object] | None = None,
    assumptions: Mapping[str, object] | None = None,
) -> MatrixRealization:
    return MatrixRealization(
        semantic_object,
        target=(row_basis, col_basis),
        matrix=matrix,
        row_basis=row_basis,
        col_basis=col_basis,
        metadata=metadata or {},
        assumptions=assumptions or {},
    )


def realize(
    semantic_object: object,
    *,
    target: object = None,
    components: object = None,
    matrix: object = None,
    chart: object = None,
    coordinates: object = None,
    frame: object = None,
    basis: object = None,
    metric: object = None,
    variance: object = None,
    metadata: Mapping[str, object] | None = None,
    assumptions: Mapping[str, object] | None = None,
) -> RealizationMap:
    if matrix is not None:
        return realize_matrix(semantic_object, matrix, row_basis=basis, metadata=metadata, assumptions=assumptions)
    if chart is not None or coordinates is not None:
        if components is None:
            raise ValueError("coordinate realization requires components")
        return realize_in_coordinates(
            semantic_object,
            components,
            chart=chart,
            coordinates=coordinates,
            metric=metric,
            variance=variance,
            metadata=metadata,
            assumptions=assumptions,
        )
    if frame is not None:
        if components is None:
            raise ValueError("frame realization requires components")
        return realize_in_frame(
            semantic_object,
            components,
            frame=frame,
            basis=basis,
            variance=variance,
            metadata=metadata,
            assumptions=assumptions,
        )
    if components is not None:
        return realize_components(
            semantic_object, components, basis=basis, variance=variance, metadata=metadata, assumptions=assumptions
        )
    return RealizationMap(semantic_object, target=target, metadata=metadata or {}, assumptions=assumptions or {})


def unrealize(realization: RealizationMap) -> object:
    return realization.semantic_object


def components_of(realization: RealizationMap) -> object:
    if not isinstance(realization, ComponentRealization):
        raise TypeError("components_of requires a ComponentRealization")
    return realization.components


def matrix_of(realization: RealizationMap) -> object:
    if not isinstance(realization, MatrixRealization):
        raise TypeError("matrix_of requires a MatrixRealization")
    return realization.matrix


def coordinates_of(realization: RealizationMap) -> tuple[object, ...]:
    if not isinstance(realization, CoordinateRealization) or realization.coordinates is None:
        raise TypeError("coordinates_of requires explicit CoordinateRealization coordinates")
    return realization.coordinates


realize_tensor = realize_components
realize_vector_field = realize_in_coordinates
realize_differential_form = realize_components
realize_connection = realize_in_coordinates
realize_metric = realize_in_coordinates

__all__ = [
    "RealizationMetadata",
    "RealizationMap",
    "ComponentRealization",
    "FrameRealization",
    "CoordinateRealization",
    "MatrixRealization",
    "realize",
    "realize_components",
    "realize_in_frame",
    "realize_in_coordinates",
    "realize_matrix",
    "unrealize",
    "components_of",
    "matrix_of",
    "coordinates_of",
    "realize_tensor",
    "realize_vector_field",
    "realize_differential_form",
    "realize_connection",
    "realize_metric",
]
