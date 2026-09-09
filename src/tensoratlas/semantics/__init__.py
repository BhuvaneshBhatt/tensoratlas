"""Canonical semantic ownership facade.

The authoritative mathematical implementations remain in their canonical modules;
this package provides the explicit semantic boundary without moving algorithms.
"""

from __future__ import annotations

from tensoratlas.core.indices import AbstractIndex, IndexType
from tensoratlas.core.manifolds import Manifold, TensorBundle, TensorKernelError, VectorBundle
from tensoratlas.core.symmetries import SlotSymmetry
from tensoratlas.core.tensor_expr import TensorExpr, TensorFactor, TensorTerm
from tensoratlas.core.tensor_heads import TensorHead
from tensoratlas.semantic_core import (
    CanonicalSemanticForm,
    SemanticNode,
    TensorSemanticIR,
    compile_semantic_ir,
    semantic_execute,
    semantic_ir,
    semantic_normalize_object,
)
from tensoratlas.semantic_ir import (
    IRProvenance,
    IRProvenanceStep,
    TensorExprKind,
    abstract_tensor_expr,
    compile_tensor_expr,
    curvature_ir,
    gamma_object_ir,
    normalize_tensor_expr,
    spin_object_ir,
    tensor_form_ir,
    to_tensor_expr,
)
from tensoratlas.semantic_ir import TensorExpr as SemanticTensorExpr

from .charts import ChartSpec, chart_spec
from .forms import ConnectionForm, CurvatureForm, SolderForm, TensorValuedFormHead, TorsionForm, tensor_valued_form_head
from .protocols import SemanticObject, is_semantic_object, require_semantic_object
from .spinors import *

__all__ = [name for name in globals() if not name.startswith("_")]
