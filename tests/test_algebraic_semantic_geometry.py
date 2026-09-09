from __future__ import annotations

import sympy as sp

from tensoratlas.algebraic_semantic_geometry import (
    FullFrameHodgeContext,
    algebraic_multi_term_identity_equivalent,
    algebraic_multi_term_tensor_identity_engine,
    component_tensor_change_basis_higher_rank,
    component_tensor_with_derived_geometry,
    full_frame_metric_codifferential,
    full_frame_metric_hodge,
    unified_semantic_subsystem_execute,
)
from tensoratlas.basis import cotangent_basis, tangent_basis
from tensoratlas.charts import get_chart
from tensoratlas.exterior_geometry import ExteriorFormNF
from tensoratlas.geometry_components import component_tensor_field
from tensoratlas.tensor_core import TensorObject
from tensoratlas.tensor_indices import IndexedTensor, TensorIndex


def _tensor(name: str, variance: str, *, symmetry=None):
    chart = get_chart("Euclidean", "Cartesian", 2)
    tb = tangent_basis(chart)
    cb = cotangent_basis(chart)
    slot_bases = tuple(tb if v == "u" else cb for v in variance)
    arr = sp.MutableDenseNDimArray.zeros(*([2] * len(variance)))
    return TensorObject(
        chart=chart,
        components=arr,
        variance_spec=variance,
        slot_bases=slot_bases,
        name=name,
        symmetry_metadata=dict(symmetry or {}),
    )


def test_algebraic_coefficient_cancellation():
    T = _tensor("T", "ul")
    term = IndexedTensor(T, (TensorIndex("i", "u"), TensorIndex("i", "l")))
    rep = algebraic_multi_term_tensor_identity_engine([(2, term), (-2, term)])
    assert rep.terms == tuple()


def test_algebraic_order_insensitive_equivalence():
    T = _tensor("T", "ul")
    U = _tensor("U", "ul")
    t1 = IndexedTensor(T, (TensorIndex("i", "u"), TensorIndex("i", "l")))
    t2 = IndexedTensor(U, (TensorIndex("a", "u"), TensorIndex("a", "l")))
    assert algebraic_multi_term_identity_equivalent([(2, t1), (3, t2)], [(3, t2), (2, t1)])


def test_unified_semantic_subsystem_execute():
    rep = unified_semantic_subsystem_execute(sp.Add(sp.Symbol("x"), 0, evaluate=False), subsystem="scalar")
    assert rep.subsystem == "scalar"
    assert isinstance(rep.fingerprint, tuple)


def test_higher_rank_basis_change_identity():
    chart = get_chart("Euclidean", "Cartesian", 2)
    field = component_tensor_field("T", chart, "uu", [[1, 2], [3, 4]])
    out = component_tensor_change_basis_higher_rank(field, sp.eye(2))
    assert out.components[0, 1] == 2


def test_component_tensor_with_derived_geometry_scalar():
    chart = get_chart("Euclidean", "Cartesian", 2)
    x, y = chart.symbols()
    field = component_tensor_field("phi", chart, "", sp.MutableDenseNDimArray(sp.Array(sp.sympify(x**2 + y))))
    rep = component_tensor_with_derived_geometry(field)
    assert rep.gradient is not None


def test_full_frame_metric_hodge_and_codifferential():
    ctx = FullFrameHodgeContext(2, sp.Matrix([[2, 1], [1, 3]]), ("e0", "e1"), ("e0", "e1"))
    form = ExteriorFormNF(2, {(0,): sp.Integer(1)}, basis_labels=("e0", "e1"), metadata={})
    star = full_frame_metric_hodge(form, ctx)
    assert isinstance(star.terms, dict)
    x0, x1 = sp.symbols("x0 x1")
    form2 = ExteriorFormNF(2, {(0,): x0, (1,): x1}, basis_labels=("e0", "e1"), metadata={})
    delta = full_frame_metric_codifferential(form2, ctx, coordinates=(x0, x1))
    assert isinstance(delta.terms, dict)
