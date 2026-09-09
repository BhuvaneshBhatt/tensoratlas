import sympy as sp

from tensoratlas.algebraic import cp_decompose


def test_nonnegative_cp_rejects_negative_tensor():
    tensor = [[[1, 0], [0, 0]], [[0, 0], [0, -1]]]
    try:
        cp_decompose(tensor, rank=2, method="numerical", nonnegative=True, rng=0)
    except ValueError as exc:
        assert "nonnegative tensor" in str(exc)
    else:
        raise AssertionError("expected nonnegative tensor validation")


def test_nonnegative_cp_recovers_diagonal_rank_two_tensor_with_restarts():
    tensor = sp.ImmutableDenseNDimArray(
        [sp.Rational(2, 5), 0, 0, 0, 0, 0, 0, sp.Rational(3, 5)],
        (2, 2, 2),
    ).tolist()
    result = cp_decompose(
        tensor,
        rank=2,
        method="numerical",
        nonnegative=True,
        rng=1,
        restarts=8,
        tolerance=1e-7,
    )
    assert result.converged is True
    assert result.method == "nonnegative-als"
    assert float(result.residual) <= 1e-7
    assert all(float(value) >= 0 for component in result.factors for vector in component for value in vector)
