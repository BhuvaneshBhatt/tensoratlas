"""Protocols for declaration/IR objects at the semantic boundary."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class SemanticObject(Protocol):
    """Marker protocol for objects usable as semantic pipeline inputs."""


def is_semantic_object(obj: Any) -> bool:
    module = getattr(type(obj), "__module__", "")
    return module.startswith(
        (
            "tensoratlas.semantics",
            "tensoratlas.semantic_",
            "tensoratlas.core.manifolds",
            "tensoratlas.core.indices",
            "tensoratlas.core.tensor_heads",
            "tensoratlas.core.tensor_expr",
            "tensoratlas.connection_curvature",
            "tensoratlas.exterior_spin_algebra",
        )
    )


def require_semantic_object(obj: Any, operation: str = "operation") -> Any:
    if not is_semantic_object(obj):
        raise TypeError(f"{operation} requires a semantic TensorAtlas object, got {type(obj).__name__}")
    return obj
