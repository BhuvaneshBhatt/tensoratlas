from __future__ import annotations

import sympy as sp


def test_boundary_types_and_subsystem_plan():
    from tensoratlas.layers import LayerKind
    from tensoratlas.normalization import NormalizedExpression
    from tensoratlas.realizations import RealizationContext
    from tensoratlas.semantics.forms import TensorValuedFormHead

    head = TensorValuedFormHead("A", 1, (1, -1))
    normalized = NormalizedExpression(head, provenance=("test",))
    plan = RealizationContext().plan_for(normalized)
    assert normalized.layer is LayerKind.NORMALIZED
    assert plan.subsystem == "tensor_valued_forms"
    assert plan.is_complete


def test_realization_metadata_contract():
    from tensoratlas.realizations import realize_in_coordinates

    x, y = sp.symbols("x y")
    realized = realize_in_coordinates("v", (x, y), coordinates=(x, y), variance=(1,), metadata={"backend": "sympy"})
    meta = realized.standardized_metadata()
    assert realized.backend == "sympy"
    assert realized.rank == 1
    assert realized.component_shape == (2,)
    assert meta["variance"] == (1,)
    assert meta["backend"] == "sympy"


def test_vector_calculus_canonical_facade_parity():
    from tensoratlas.core.vector_calculus import gradient as legacy_gradient
    from tensoratlas.realizations.vector_calculus import gradient as canonical_gradient

    x, y = sp.symbols("x y")
    f = x**2 + x * y
    assert canonical_gradient(f, (x, y)) == legacy_gradient(f, (x, y))


def test_component_realization_facade_identity():
    from tensoratlas.core.components import ComponentTensor as LegacyComponentTensor
    from tensoratlas.realizations.components import ComponentTensor

    assert ComponentTensor is LegacyComponentTensor


def test_tensor_valued_form_realization_parity_before_shim():
    from tensoratlas.realizations.tensor_valued_forms import TensorValuedForm as Canonical
    from tensoratlas.tensor_valued_forms import TensorValuedForm as Legacy

    a = sp.Symbol("a")
    old = Legacy(1, (1,), {(0,): a}, label="A")
    new = Canonical(1, (1,), {(0,): a}, label="A")
    assert old.summary() == new.summary()
    assert old.exterior_derivative().summary() == new.exterior_derivative().summary()


def test_clifford_fierz_and_matrix_realization_share_baseline_ontology():
    from tensoratlas.exterior_spin_algebra import clifford_algebra
    from tensoratlas.normalization.fierz import clifford_fierz_basis, reduce_fierz_identities
    from tensoratlas.realizations.clifford_matrices import realize_gamma_matrices

    algebra = clifford_algebra(2, (2, 0, 0))
    basis = clifford_fierz_basis(2)
    normalized = reduce_fierz_identities(sp.Symbol("B"), dimension=2)
    matrices = realize_gamma_matrices(algebra)
    assert len(basis.elements) == 4
    assert normalized.normal_form == "fierz"
    g0, g1 = matrices[0].matrix, matrices[1].matrix
    assert sp.simplify(g0 * g1 + g1 * g0) == sp.zeros(2)
    assert sp.simplify(g0 * g0) == sp.eye(2)


def test_differential_geometry_realization_parity_flat_metric():
    from tensoratlas.realizations.differential_geometry import realize_christoffel, realize_scalar_curvature
    from tensoratlas.relativity.curvature import christoffel_symbols, scalar_curvature

    x, y = sp.symbols("x y")
    metric = sp.eye(2)
    c = realize_christoffel(metric, (x, y))
    s = realize_scalar_curvature(metric, (x, y))
    assert c.components == christoffel_symbols(metric, (x, y))
    assert sp.simplify(s.components - scalar_curvature(metric, (x, y))) == 0
    assert s.rank == 0


def test_curated_api_submodules_import_without_changing_root_api():
    import tensoratlas
    from tensoratlas.api import coordinate_chart
    from tensoratlas.api.pipeline import TensorPipeline
    from tensoratlas.api.realizations import RealizationContext
    from tensoratlas.api.semantics import TensorExpr

    assert callable(coordinate_chart)
    assert TensorPipeline is not None and RealizationContext is not None and TensorExpr is not None
    assert hasattr(tensoratlas, "TensorValuedForm")


def test_core_init_is_lazy_for_component_and_vector_subsystems():
    import os
    import subprocess
    import sys

    code = r"""
import sys
import tensoratlas.core as core
assert "tensoratlas.realizations.components" not in sys.modules
assert "tensoratlas.realizations.vector_calculus" not in sys.modules
assert "tensoratlas.core.components" not in sys.modules
assert "tensoratlas.core.vector_calculus" not in sys.modules
_ = core.Basis
assert "tensoratlas.realizations.components" in sys.modules
assert "tensoratlas.core.components" not in sys.modules
_ = core.coordinate_gradient
assert "tensoratlas.realizations.vector_calculus" in sys.modules
assert "tensoratlas.core.vector_calculus" not in sys.modules
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = "src:."
    subprocess.run([sys.executable, "-c", code], check=True, cwd=os.getcwd(), env=env)


def test_component_and_vector_legacy_modules_are_stage2_pure_shims():
    import ast
    from pathlib import Path

    for relative in (
        "src/tensoratlas/core/components.py",
        "src/tensoratlas/core/vector_calculus.py",
    ):
        tree = ast.parse(Path(relative).read_text(encoding="utf-8"))
        assert not any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for node in tree.body)
