"""Semantic declaration -> normalization -> component realization."""

import sympy as sp

from tensoratlas.api.normalization import normalize_expression
from tensoratlas.api.pipeline import TensorPipeline
from tensoratlas.api.realizations import RealizationContext, realize_components
from tensoratlas.api.semantics import tensor_valued_form_head

F = tensor_valued_form_head("F", 2, (-1, -1))
normalized = normalize_expression(F)
F01 = sp.Symbol("F01")
realized = realize_components(F, {(0, 1): F01}, variance=(-1, -1), metadata={"backend": "sympy"})
context = RealizationContext().with_realization(F, realized)
pipeline = TensorPipeline(F, normalized=normalized, context=context)
print(pipeline.plan().explain())
print(pipeline.compile_to_components())
