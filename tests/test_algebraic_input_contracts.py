import pytest
import sympy as sp

from tensoratlas.algebraic import (
    cp_decompose,
    determinantal_minors,
    generic_cp_identifiability,
    grouped_flatten,
    secant_expected_dimension,
    secant_parameterization,
    tensor_coordinates,
    tensor_rank_constraints,
    veronese_parameterization,
    waring_decompose,
)


@pytest.mark.parametrize("bad", [2.0, 2.5, sp.Rational(5, 2), True, sp.Symbol("n", integer=True)])
def test_tensor_shape_rejects_lossy_or_nonconcrete_dimensions(bad):
    with pytest.raises(TypeError, match="exact integer"):
        tensor_coordinates((2, bad))


@pytest.mark.parametrize("bad", [1.0, 1.5, sp.Rational(3, 2), True, sp.Symbol("r", integer=True)])
def test_rank_and_component_parameters_require_exact_integers(bad):
    matrix = sp.Matrix([[1, 0], [0, 1]])
    with pytest.raises(TypeError, match="exact integer"):
        determinantal_minors(matrix, max_rank=bad)
    with pytest.raises(TypeError, match="exact integer"):
        tensor_rank_constraints((2, 2, 2), max_rank=bad)
    with pytest.raises(TypeError, match="exact integer"):
        secant_parameterization((2, 2, 2), bad)
    with pytest.raises(TypeError, match="exact integer"):
        generic_cp_identifiability((2, 2, 2), bad)


def test_integral_sympy_values_are_accepted_without_float_coercion():
    assert tensor_coordinates((sp.Integer(2), sp.Integer(3))).dimensions == (2, 3)
    assert secant_expected_dimension((2, 2, 2), sp.Integer(2)) == 7
    assert veronese_parameterization(sp.Integer(2), sp.Integer(3)).shape == (2, 2, 2)


def test_axes_require_exact_integer_indices():
    tensor = tensor_coordinates((2, 2, 2))
    with pytest.raises(TypeError, match="exact integer"):
        grouped_flatten(tensor, (0.0,), (1, 2))


def test_decomposition_iteration_controls_reject_lossy_integers_before_numerics():
    tensor = [[[1, 0], [0, 0]], [[0, 0], [0, 1]]]
    with pytest.raises(TypeError, match="exact integer"):
        cp_decompose(tensor, rank=2, method="numerical", max_iter=5.0)
    with pytest.raises(TypeError, match="exact integer"):
        cp_decompose(tensor, rank=2, method="numerical", restarts=2.0)
    with pytest.raises(TypeError, match="exact integer"):
        waring_decompose([[[1, 0], [0, 0]], [[0, 0], [0, 0]]], rank=1, max_iter=5.0)


@pytest.mark.parametrize("method", ["als", "banana", "", None])
def test_decomposition_methods_are_explicit_choices(method):
    tensor = [[[1, 0], [0, 0]], [[0, 0], [0, 1]]]
    with pytest.raises(ValueError, match="method must be one of"):
        cp_decompose(tensor, rank=2, method=method)
