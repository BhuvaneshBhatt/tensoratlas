"""Realization context and subsystem-aware compilation plans."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping

from tensoratlas.layers import LayerKind
from tensoratlas.normalization.expressions import NormalizedExpression

from .adapters import ComponentRealization, MatrixRealization, RealizationMap


def _expr(value: Any) -> Any:
    return value.expression if isinstance(value, NormalizedExpression) else value


def subsystem_for(value: Any) -> str:
    obj = _expr(value)
    mod = getattr(type(obj), "__module__", "")
    name = type(obj).__name__.lower()
    if "tensor_valued" in mod or "form" in name:
        return "tensor_valued_forms"
    if "spin" in mod or "cliff" in mod or "gamma" in name or "fierz" in name:
        return "clifford_fierz"
    if "connection_curvature" in mod or "curvature" in name or "riemann" in name or "ricci" in name:
        return "differential_geometry"
    if "vector" in name or "calculus" in mod:
        return "vector_calculus"
    return "generic"


@dataclass(frozen=True, slots=True)
class RealizationPlan:
    expression: Any
    subsystem: str = "generic"
    target: str = "components"
    steps: tuple[str, ...] = ()
    diagnostics: tuple[str, ...] = ()

    @property
    def layer(self) -> LayerKind:
        return LayerKind.REALIZED

    @property
    def is_complete(self) -> bool:
        return not self.diagnostics

    def explain(self) -> str:
        return " -> ".join(self.steps) if self.steps else f"realize {self.subsystem} as {self.target}"


@dataclass(frozen=True, slots=True)
class RealizationContext:
    chart: Any | None = None
    frame: Any | None = None
    maps: Mapping[Any, RealizationMap] = field(default_factory=dict, compare=False, hash=False)
    assumptions: Mapping[str, Any] = field(default_factory=dict, compare=False, hash=False)
    metadata: Mapping[str, Any] = field(default_factory=dict, compare=False, hash=False)

    @property
    def layer(self) -> LayerKind:
        return LayerKind.REALIZED

    def with_realization(self, semantic_object: Any, realization: RealizationMap) -> "RealizationContext":
        maps = dict(self.maps)
        maps[semantic_object] = realization
        return replace(self, maps=maps)

    def realization_for(self, semantic_object: Any) -> RealizationMap | None:
        return self.maps.get(semantic_object)

    def plan_for(self, expression: Any, *, target: str = "components") -> RealizationPlan:
        subsystem = subsystem_for(expression)
        defaults = {
            "vector_calculus": ("resolve coordinate context", "apply vector-calculus operator"),
            "tensor_valued_forms": ("resolve form realization", "apply graded/form operation"),
            "clifford_fierz": ("resolve Clifford representation", "apply Clifford/Fierz normalization"),
            "differential_geometry": ("resolve metric/connection", "lower curvature operation"),
            "generic": ("resolve realization",),
        }
        return RealizationPlan(expression, subsystem=subsystem, target=target, steps=defaults[subsystem])


def compile_to_components(expression: Any, context: RealizationContext | None = None) -> Any:
    obj = _expr(expression)
    if isinstance(obj, ComponentRealization):
        return obj.components
    if isinstance(obj, RealizationMap):
        if hasattr(obj, "components"):
            return obj.components
        raise TypeError("realization does not contain components")
    if context is not None:
        mapped = context.realization_for(obj)
        if mapped is not None:
            return compile_to_components(mapped, context)
    return obj


def compile_to_matrix(expression: Any, context: RealizationContext | None = None) -> Any:
    obj = _expr(expression)
    if isinstance(obj, MatrixRealization):
        return obj.matrix
    if context is not None:
        mapped = context.realization_for(obj)
        if mapped is not None:
            return compile_to_matrix(mapped, context)
    if hasattr(obj, "as_matrix"):
        return obj.as_matrix()
    return obj


def compile_to_sympy(expression: Any, context: RealizationContext | None = None) -> Any:
    obj = _expr(expression)
    if isinstance(obj, MatrixRealization):
        return obj.matrix
    if isinstance(obj, ComponentRealization):
        return obj.components
    if context is not None:
        mapped = context.realization_for(obj)
        if mapped is not None:
            return compile_to_sympy(mapped, context)
    return obj
