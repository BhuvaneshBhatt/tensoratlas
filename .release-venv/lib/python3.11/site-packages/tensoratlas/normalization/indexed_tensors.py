"""Normalization and equivalence operations for indexed tensors."""

from __future__ import annotations

from tensoratlas.tensor_indices import (
    IndexedCanonicalizationReport,
    IndexedNormalizationConfig,
    IndexedRewriteEngine,
    IndexedRewriteRule,
    PatternRewriteRule,
    alpha_rename_dummies,
    canonical_indexed_form,
    canonicalize_indexed_expression,
    contract_by_index_names,
    default_indexed_rewrite_rules,
    indexed_canonical_report,
    indexed_equal,
    indexed_equivalent,
    normalize_indexed_expression,
    rewrite_fixed_point,
    rewrite_with_patterns,
    stronger_indexed_equal,
    trace_by_index_name,
)

__all__ = [
    "IndexedCanonicalizationReport",
    "IndexedNormalizationConfig",
    "IndexedRewriteEngine",
    "IndexedRewriteRule",
    "PatternRewriteRule",
    "alpha_rename_dummies",
    "canonical_indexed_form",
    "canonicalize_indexed_expression",
    "contract_by_index_names",
    "default_indexed_rewrite_rules",
    "indexed_canonical_report",
    "indexed_equal",
    "indexed_equivalent",
    "normalize_indexed_expression",
    "rewrite_fixed_point",
    "rewrite_with_patterns",
    "stronger_indexed_equal",
    "trace_by_index_name",
]
