"""Semantic declarations for abstract-index tensor expressions.

The definitions are sourced from the established abstract-tensor engine while
normalization entry points are exposed separately from
:mod:`tensoratlas.normalization.abstract_tensors`.
"""

from __future__ import annotations

from tensoratlas.abstract_tensor import (
    AbstractTensorExpr,
    Connection,
    CovariantDerivativeOperator,
    Index,
    IndexType,
    Metric,
    TensorAtlasAbstractExpr,
    TensorHead,
    Torsion,
    abstract_index_type,
    abstract_tensor_head,
    connection,
    covariant_derivative_operator,
    index_type,
    metric,
    tensor_head,
    torsion,
)

__all__ = [
    "AbstractTensorExpr",
    "Connection",
    "CovariantDerivativeOperator",
    "Index",
    "IndexType",
    "Metric",
    "TensorAtlasAbstractExpr",
    "TensorHead",
    "Torsion",
    "abstract_index_type",
    "abstract_tensor_head",
    "connection",
    "covariant_derivative_operator",
    "index_type",
    "metric",
    "tensor_head",
    "torsion",
]
