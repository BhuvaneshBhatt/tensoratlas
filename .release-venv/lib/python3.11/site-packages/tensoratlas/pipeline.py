"""Canonical declare → normalize → realize orchestration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from tensoratlas.normalization import NormalizedExpression, normalize_expression
from tensoratlas.realizations import RealizationContext, compile_to_components, compile_to_matrix, compile_to_sympy


@dataclass(frozen=True, slots=True)
class TensorPipeline:
    semantic_expr: Any
    normalized: NormalizedExpression | None = None
    context: RealizationContext | None = None

    def normalize(self) -> "TensorPipeline":
        return replace(self, normalized=normalize_expression(self.semantic_expr))

    def with_context(self, context: RealizationContext) -> "TensorPipeline":
        return replace(self, context=context)

    def plan(self, *, target: str = "components"):
        return (self.context or RealizationContext()).plan_for(self.normalized or self.semantic_expr, target=target)

    def compile_to_components(self):
        return compile_to_components(self.normalized or self.semantic_expr, self.context)

    def compile_to_matrix(self):
        return compile_to_matrix(self.normalized or self.semantic_expr, self.context)

    def compile_to_sympy(self):
        return compile_to_sympy(self.normalized or self.semantic_expr, self.context)


def pipeline_for(expression: Any) -> TensorPipeline:
    return TensorPipeline(expression)
