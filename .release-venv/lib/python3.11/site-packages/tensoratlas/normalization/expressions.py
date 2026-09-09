"""Typed normalization results over the authoritative baseline normalizers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from tensoratlas.layers import LayerKind


@dataclass(frozen=True, slots=True)
class NormalizedExpression:
    expression: object
    normal_form: str = "tensoratlas"
    assumptions: Mapping[str, object] = field(default_factory=dict, compare=False, hash=False)
    provenance: tuple[str, ...] = ()

    @property
    def layer(self) -> LayerKind:
        return LayerKind.NORMALIZED


def normalize_expression(
    expression: object, *, assumptions: Mapping[str, object] | None = None
) -> NormalizedExpression:
    """Normalize using the richest existing baseline engine applicable to ``expression``."""
    provenance: list[str] = []
    result = expression
    try:
        from tensoratlas.semantic_ir import TensorExpr, normalize_tensor_expr

        if isinstance(expression, TensorExpr):
            result = normalize_tensor_expr(expression)
            provenance.append("semantic_ir.normalize_tensor_expr")
            return NormalizedExpression(result, "semantic_ir", assumptions or {}, tuple(provenance))
    except (ImportError, TypeError, ValueError):
        pass
    try:
        from tensoratlas.semantic_core import SemanticNode, normalize_semantic_node

        if isinstance(expression, SemanticNode):
            result = normalize_semantic_node(expression)
            provenance.append("semantic_core.normalize_semantic_node")
            return NormalizedExpression(result, "semantic_core", assumptions or {}, tuple(provenance))
    except (ImportError, TypeError, ValueError):
        pass
    provenance.append("identity")
    return NormalizedExpression(result, "identity", assumptions or {}, tuple(provenance))


def normalized_expression(expression: object, **kwargs) -> NormalizedExpression:
    return normalize_expression(expression, **kwargs)
