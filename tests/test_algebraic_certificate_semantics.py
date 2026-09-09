import sympy as sp

from tensoratlas.algebraic import (
    cp_decompose,
    generic_cp_identifiability,
    tensor_rank,
    tensor_rank_constraints,
)


def test_flattening_constraints_do_not_overclaim_higher_cp_rank():
    result = tensor_rank_constraints((3, 3, 3), max_rank=2)
    assert result.equations
    assert result.necessary is True
    assert result.sufficient is False


def test_kruskal_failure_is_inconclusive_not_nonidentifiability():
    result = generic_cp_identifiability((2, 2, 2), 3)
    assert result.identifiable is None
    assert result.certified is False
    assert result.lhs < result.threshold


def test_exact_rank_api_preserves_interval_when_certificates_do_not_meet():
    tensor = sp.MutableDenseNDimArray.zeros(2, 2, 2)
    tensor[0, 0, 0] = 1
    tensor[0, 1, 1] = 1
    tensor[1, 0, 1] = 1
    result = tensor_rank(tensor.tolist(), method="exact")
    assert result.lower_bound == 2
    assert result.upper_bound >= 2
    if result.lower_bound < result.upper_bound:
        assert result.rank is None
        assert result.exact is False


def test_numerical_cp_fit_is_not_relabelled_exact():
    tensor = [
        [[0.4, 0.0], [0.0, 0.0]],
        [[0.0, 0.0], [0.0, 0.6]],
    ]
    result = cp_decompose(
        tensor,
        rank=2,
        method="numerical",
        nonnegative=True,
        rng=1,
        restarts=4,
        tolerance=1e-7,
    )
    assert result.converged is True
    assert result.exact is False
    assert float(result.residual) <= 1e-7


def test_rank_one_exact_decomposition_is_a_true_certificate():
    tensor = [[[1, 3], [2, 6]], [[4, 12], [8, 24]]]
    result = tensor_rank(tensor)
    assert result.rank == 1
    assert result.lower_bound == result.upper_bound == 1
    assert result.exact is True
    assert result.decomposition is not None
    assert result.decomposition.exact is True
    assert result.decomposition.residual == 0
