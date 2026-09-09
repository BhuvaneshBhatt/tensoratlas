import sympy as sp

from tensoratlas.algebraic import (
    flattening_constraints,
    grouped_flatten,
    segre_equations,
    segre_parameterization,
    segre_variety,
    tensor_coordinates,
)


def test_grouped_flatten_preserves_axis_order():
    tensor = [[[0, 1], [2, 3]], [[4, 5], [6, 7]]]
    matrix = grouped_flatten(tensor, (0,), (1, 2))
    assert matrix == sp.Matrix([[0, 1, 2, 3], [4, 5, 6, 7]])


def test_grouped_flatten_validates_partition():
    tensor = tensor_coordinates((2, 2, 2))
    try:
        grouped_flatten(tensor, (0,), (0, 1))
    except ValueError as exc:
        assert "partition" in str(exc)
    else:
        raise AssertionError("expected an invalid-axis-partition error")


def test_matrix_segre_equations_are_two_by_two_minors():
    coords = tensor_coordinates((2, 3), prefix="p")
    equations = segre_equations((2, 3), coordinates=coords)
    assert len(equations) == 3
    expected = set(flattening_constraints(coords, (0,), (1,), max_rank=1))
    assert {sp.expand(eq) for eq in equations} == {sp.expand(eq) for eq in expected}
    for equation in equations:
        assert sp.Poly(equation).total_degree() == 2


def test_segre_parameterization_annihilates_equations():
    variety = segre_variety((2, 2, 2), coordinate_prefix="p")
    mapping = variety.parameterization.mapping
    assert variety.shape == (2, 2, 2)
    assert variety.equations
    assert all(sp.expand(equation.subs(mapping)) == 0 for equation in variety.equations)


def test_segre_parameterization_uses_one_factor_per_axis():
    param = segre_parameterization((2, 3))
    assert tuple(len(factor) for factor in param.parameters) == (2, 3)
    assert len(param.mapping) == 6
