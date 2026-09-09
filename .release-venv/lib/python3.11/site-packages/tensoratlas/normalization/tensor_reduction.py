"""Canonical reduction operations for generic tensor expressions."""

from __future__ import annotations

from tensoratlas.tensor_algebra import (
    IndexedReductionReport,
    IndexedReductionStep,
    TensorReductionReport,
    canonical_reduce_contraction_graph,
    contraction_graph_key,
    last_tensor_reduction_report,
    normalize_contraction_graph,
    tensor_reduce,
    tensor_reduce_component_staged,
    tensor_reduce_indexed_staged,
    tensor_reduce_native,
    unified_tensor_rewrite_pipeline,
)

__all__ = [
    "IndexedReductionReport",
    "IndexedReductionStep",
    "TensorReductionReport",
    "canonical_reduce_contraction_graph",
    "contraction_graph_key",
    "last_tensor_reduction_report",
    "normalize_contraction_graph",
    "tensor_reduce",
    "tensor_reduce_component_staged",
    "tensor_reduce_indexed_staged",
    "tensor_reduce_native",
    "unified_tensor_rewrite_pipeline",
]
