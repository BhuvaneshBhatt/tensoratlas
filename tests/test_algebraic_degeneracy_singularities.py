"""Degenerate and singular cases for tensor geometry and decomposition."""

from tensoratlas.algebraic import (
    cp_decompose,
    generic_cp_identifiability,
    tensor_rank,
    tensor_rank_constraints,
)


def test_zero_tensor_has_exact_rank_zero():
    result = tensor_rank([[[0, 0], [0, 0]], [[0, 0], [0, 0]]], method="exact")
    assert result.rank == 0
    assert result.lower_bound == result.upper_bound == 0
    assert result.exact is True


def test_failed_kruskal_condition_stays_inconclusive_for_overspecified_rank():
    result = generic_cp_identifiability((2, 2, 2), 3)
    assert result.identifiable is None
    assert result.certified is False


def test_higher_rank_flattening_constraints_remain_only_necessary():
    result = tensor_rank_constraints((3, 3, 3), max_rank=2)
    assert result.equations
    assert result.necessary is True
    assert result.sufficient is False


def test_tiny_iteration_budget_does_not_turn_numerical_fit_into_exact_certificate():
    tensor = [
        [[0.4, 0.0], [0.0, 0.0]],
        [[0.0, 0.0], [0.0, 0.6]],
    ]
    result = cp_decompose(
        tensor,
        rank=2,
        method="numerical",
        nonnegative=True,
        rng=3,
        restarts=1,
        max_iter=1,
        tolerance=1e-14,
    )
    assert result.exact is False
    assert float(result.residual) >= 0.0
