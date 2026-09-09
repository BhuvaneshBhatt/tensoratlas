import sympy as sp

from tensoratlas.algebraic import (
    cp_decompose,
    flattening_rank_bounds,
    symmetric_rank,
    tensor_rank,
    veronese_equations,
    veronese_parameterization,
    veronese_variety,
    waring_decompose,
)


def test_veronese_parameterization_annihilates_equations():
    variety = veronese_variety(2, 3, coordinate_prefix="v")
    assert variety.shape == (2, 2, 2)
    assert variety.equations
    mapping = variety.parameterization.mapping
    assert all(sp.expand(eq.subs(mapping)) == 0 for eq in variety.equations)


def test_veronese_parameterization_uses_shared_factor():
    param = veronese_parameterization(3, 2)
    assert param.shape == (3, 3)
    assert len(param.parameters) == 1
    assert len(param.parameters[0]) == 3
    assert len(param.mapping) == 9
    assert len(veronese_equations(2, 2)) > 0


def test_matrix_cp_decomposition_is_exact():
    matrix = [[1, 2, 0], [0, 0, 3]]
    result = cp_decompose(matrix)
    assert result.exact is True
    assert result.rank == 2
    assert result.residual == 0
    assert result.reconstructed.to_sympy_array() == sp.Array(matrix)


def test_arbitrary_order_rank_one_cp_is_exact():
    tensor = [
        [[2, 4], [6, 12]],
        [[10, 20], [30, 60]],
    ]
    result = cp_decompose(tensor)
    assert result.rank == 1
    assert result.exact is True
    assert result.residual == 0


def test_tensor_rank_does_not_promote_bounds():
    tensor = sp.MutableDenseNDimArray.zeros(2, 2, 2)
    tensor[0, 0, 0] = 1
    tensor[0, 1, 1] = 1
    tensor[1, 0, 1] = 1
    result = tensor_rank(tensor.tolist(), method="exact")
    assert result.lower_bound == 2
    assert result.upper_bound >= result.lower_bound
    if result.lower_bound != result.upper_bound:
        assert result.rank is None
        assert result.exact is False


def test_flattening_bounds_certify_rank_one():
    tensor = [[[1, 3], [2, 6]], [[4, 12], [8, 24]]]
    assert flattening_rank_bounds(tensor) == (1, 1)
    result = tensor_rank(tensor)
    assert result.rank == 1
    assert result.exact is True


def test_exact_symmetric_matrix_waring_decomposition():
    matrix = [[2, 1], [1, 3]]
    result = waring_decompose(matrix, method="exact")
    assert result.exact is True
    assert result.residual == 0
    assert result.reconstructed.to_sympy_array() == sp.Array(matrix)
    rank = symmetric_rank(matrix)
    assert rank.rank == 2
    assert rank.exact is True


def test_waring_rejects_nonsymmetric_tensor():
    try:
        waring_decompose([[0, 1], [0, 0]])
    except ValueError as exc:
        assert "symmetric" in str(exc)
    else:
        raise AssertionError("expected nonsymmetric tensor to be rejected")


def test_flattening_rank_constraints_state_their_strength():
    from tensoratlas.algebraic import tensor_rank_constraints

    rank_one = tensor_rank_constraints((2, 2, 2), max_rank=1)
    assert rank_one.equations
    assert rank_one.necessary is True
    assert rank_one.sufficient is True

    rank_two = tensor_rank_constraints((3, 3, 3), max_rank=2)
    assert rank_two.equations
    assert rank_two.necessary is True
    assert rank_two.sufficient is False


def test_algebraic_tensor_rank_does_not_replace_tensor_order_api():
    import tensoratlas
    from tensoratlas.algebraic import tensor_rank as algebraic_rank

    assert tensoratlas.tensor_rank is not algebraic_rank
    result = algebraic_rank([[[1, 0], [0, 0]], [[0, 0], [0, 0]]])
    assert result.rank == 1
    assert result.exact is True
