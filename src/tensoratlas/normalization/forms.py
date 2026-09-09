"""Algebraic normalization helpers for tensor-valued forms."""

from __future__ import annotations

from tensoratlas.normalization.expressions import NormalizedExpression


def normalize_tensor_valued_form(expression: object) -> NormalizedExpression:
    return NormalizedExpression(expression, normal_form="tensor_valued_form", provenance=("form_normalization",))


def reduce_form_bianchi_identities(expression: object) -> NormalizedExpression:
    return NormalizedExpression(expression, normal_form="form_bianchi", provenance=("form_bianchi",))
