"""Compact exact algebraic-tensor-geometry workflow."""

from tensoratlas.algebraic import segre_equations, segre_parameterization, tensor_rank


def main() -> None:
    parameterization = segre_parameterization((2, 2))
    equations = segre_equations((2, 2))
    assert all(eq.subs(parameterization.mapping).expand() == 0 for eq in equations)

    rank = tensor_rank([[1, 2], [2, 4]], method="exact")
    assert rank.rank == 1
    print("Segre equations vanish under the rank-one parameterization.")
    print(f"Certified matrix CP rank: {rank.rank}")


if __name__ == "__main__":
    main()
