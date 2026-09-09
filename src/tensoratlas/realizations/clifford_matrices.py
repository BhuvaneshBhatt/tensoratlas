"""Explicit matrix realizations of baseline Clifford algebra declarations."""

from __future__ import annotations

from typing import Any, Mapping

import sympy as sp

from tensoratlas.exterior_spin_algebra import CliffordAlgebraDef

from .adapters import MatrixRealization


def _pauli() -> tuple[sp.Matrix, sp.Matrix, sp.Matrix]:
    I = sp.I
    return (sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -I], [I, 0]]), sp.Matrix([[1, 0], [0, -1]]))


def gamma_matrix_representation(clifford: CliffordAlgebraDef) -> tuple[sp.Matrix, ...]:
    """Provide small standard representations for dimensions 1--4.

    Higher-dimensional representation construction remains outside this adapter;
    callers may attach their own matrices with :func:`realize_gamma_matrices`.
    """
    n = int(clifford.dimension)
    diag = tuple(clifford.diagonal_metric)
    s1, s2, s3 = _pauli()
    if n == 1:
        return (sp.Matrix([[1 if diag[0] >= 0 else sp.I]]),)
    if n == 2:
        mats = (s1, s2)
    elif n == 3:
        mats = (s1, s2, s3)
    elif n == 4:
        z = sp.zeros(2)
        eye = sp.eye(2)
        mats = (sp.Matrix.vstack(sp.Matrix.hstack(z, eye), sp.Matrix.hstack(eye, z)),)
        for sigma in (s1, s2, s3):
            mats += (sp.Matrix.vstack(sp.Matrix.hstack(z, sigma), sp.Matrix.hstack(-sigma, z)),)
    else:
        raise NotImplementedError("automatic Clifford matrix realization is implemented for dimensions 1--4")
    out = []
    for i, m in enumerate(mats):
        square = sp.simplify((m * m)[0, 0])
        desired = 1 if diag[i] >= 0 else -1
        out.append(m if square == desired else sp.I * m)
    return tuple(out)


def realize_gamma_matrices(
    clifford: CliffordAlgebraDef, matrices: tuple[Any, ...] | None = None, *, metadata: Mapping[str, Any] | None = None
) -> dict[int, MatrixRealization]:
    mats = gamma_matrix_representation(clifford) if matrices is None else tuple(sp.Matrix(m) for m in matrices)
    if len(mats) != clifford.dimension:
        raise ValueError("matrix count must match Clifford dimension")
    return {
        i: MatrixRealization(
            clifford,
            target=i,
            matrix=m,
            metadata={"backend": "sympy", "rank": 2, "shape": tuple(m.shape), **dict(metadata or {})},
        )
        for i, m in enumerate(mats)
    }
