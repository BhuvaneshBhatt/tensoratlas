"""Tensor-rank bounds and low-rank tensor decompositions."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
from math import prod
from typing import Any

import sympy as sp

from tensoratlas.core.symbolic_arrays import TensorArray

from ._validation import choice, exact_integer, exact_shape
from .varieties import grouped_flatten


@dataclass(frozen=True, slots=True)
class CPDecompositionResult:
    """Canonical polyadic decomposition of a finite tensor.

    ``factors[k]`` contains the mode vectors of component ``k``.  Each
    component therefore represents ``weights[k] * outer(*factors[k])``.
    """

    weights: tuple[Any, ...]
    factors: tuple[tuple[tuple[Any, ...], ...], ...]
    reconstructed: TensorArray
    residual: Any
    rank: int
    converged: bool
    exact: bool
    method: str


@dataclass(frozen=True, slots=True)
class TensorRankResult:
    """Certified tensor-rank information without promoting bounds to rank."""

    rank: int | None
    lower_bound: int
    upper_bound: int
    exact: bool
    decomposition: CPDecompositionResult | None = None
    certificates: tuple[str, ...] = ()
    method: str = "flattenings"


def _as_tensor(tensor) -> TensorArray:
    return tensor if isinstance(tensor, TensorArray) else TensorArray(tensor)


def _indices(shape):
    return product(*(range(dim) for dim in shape))


def _is_zero(tensor: TensorArray) -> bool:
    return all(sp.simplify(tensor.component(index)) == 0 for index in _indices(tensor.dimensions))


def _unique_flattenings(rank: int):
    axes = tuple(range(rank))
    for width in range(1, rank):
        for rows in combinations(axes, width):
            cols = tuple(axis for axis in axes if axis not in rows)
            if rows > cols:
                continue
            yield rows, cols


def flattening_rank_bounds(tensor) -> tuple[int, int]:
    """Return rigorous CP-rank bounds from matrix flattenings and basis slices."""
    arr = _as_tensor(tensor)
    if arr.rank < 2:
        raise ValueError("CP rank requires a tensor of order at least two")
    if _is_zero(arr):
        return 0, 0
    lower = max(grouped_flatten(arr, rows, cols).rank() for rows, cols in _unique_flattenings(arr.rank))
    if lower == 1 and _rank_one_factors(arr) is not None:
        return 1, 1
    upper = min(prod(dim for axis, dim in enumerate(arr.dimensions) if axis != mode) for mode in range(arr.rank))
    return int(lower), int(upper)


def _rank_one_factors(arr: TensorArray):
    pivot = None
    for index in _indices(arr.dimensions):
        value = sp.simplify(arr.component(index))
        if value != 0:
            pivot = (index, value)
            break
    if pivot is None:
        return None
    pivot_index, weight = pivot
    factors = []
    for mode, dim in enumerate(arr.dimensions):
        vector = []
        for i in range(dim):
            index = list(pivot_index)
            index[mode] = i
            vector.append(sp.simplify(arr.component(tuple(index)) / weight))
        factors.append(tuple(vector))
    for index in _indices(arr.dimensions):
        expected = sp.simplify(weight * sp.prod(factors[mode][index[mode]] for mode in range(arr.rank)))
        if sp.simplify(arr.component(index) - expected) != 0:
            return None
    return sp.simplify(weight), tuple(factors)


def _reconstruct(shape, weights, factors) -> TensorArray:
    values = []
    for index in _indices(shape):
        value = 0
        for weight, component in zip(weights, factors, strict=True):
            value += weight * sp.prod(component[mode][index[mode]] for mode in range(len(shape)))
        values.append(sp.simplify(value))
    return TensorArray(sp.ImmutableDenseNDimArray(values, shape).tolist())


def _exact_residual(left: TensorArray, right: TensorArray):
    differences = [sp.simplify(left.component(index) - right.component(index)) for index in _indices(left.dimensions)]
    if all(value == 0 for value in differences):
        return sp.Integer(0)
    return sp.sqrt(sp.Add(*(value**2 for value in differences)))


def _exact_matrix_cp(arr: TensorArray) -> CPDecompositionResult:
    matrix = grouped_flatten(arr, (0,), (1,))
    if matrix.rank() == 0:
        reconstructed = TensorArray(sp.zeros(*matrix.shape).tolist())
        return CPDecompositionResult((), (), reconstructed, sp.Integer(0), 0, True, True, "matrix-rank-decomposition")
    columns, rows = matrix.rank_decomposition()
    factors = tuple((tuple(columns[:, k]), tuple(rows[k, :])) for k in range(columns.cols))
    weights = tuple(sp.Integer(1) for _ in factors)
    reconstructed = _reconstruct(arr.dimensions, weights, factors)
    return CPDecompositionResult(
        weights,
        factors,
        reconstructed,
        _exact_residual(arr, reconstructed),
        len(factors),
        True,
        True,
        "matrix-rank-decomposition",
    )


def _numeric_cp(
    arr: TensorArray,
    rank: int,
    *,
    symmetric: bool,
    nonnegative: bool,
    max_iter: int,
    tolerance: float,
    rng,
):
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("numerical CP decomposition requires NumPy") from exc

    data = np.asarray(arr.to_sympy_array().tolist(), dtype=float)
    generator = np.random.default_rng(rng)
    if nonnegative and np.any(data < 0):
        raise ValueError("nonnegative CP decomposition requires a nonnegative tensor")
    if nonnegative:
        matrices = [generator.random(size=(dim, rank)) + 1e-12 for dim in data.shape]
    else:
        matrices = [generator.normal(size=(dim, rank)) for dim in data.shape]
    if symmetric:
        if len(set(data.shape)) != 1:
            raise ValueError("symmetric CP decomposition requires equal mode dimensions")
        shared = sum(matrices) / len(matrices)
        matrices = [shared.copy() for _ in matrices]

    converged = False
    previous = float("inf")
    for _ in range(max_iter):
        for mode, dim in enumerate(data.shape):
            other_axes = tuple(axis for axis in range(data.ndim) if axis != mode)
            other_shape = tuple(data.shape[axis] for axis in other_axes)
            design = np.empty((prod(other_shape), rank), dtype=float)
            keys = list(product(*(range(size) for size in other_shape)))
            for row, key in enumerate(keys):
                for component in range(rank):
                    term = 1.0
                    for pos, axis in enumerate(other_axes):
                        term *= matrices[axis][key[pos], component]
                    design[row, component] = term
            updated = np.empty((dim, rank), dtype=float)
            for i in range(dim):
                slices = [slice(None)] * data.ndim
                slices[mode] = i
                target = np.asarray(data[tuple(slices)]).reshape(-1)
                solution = np.linalg.lstsq(design, target, rcond=None)[0]
                updated[i, :] = np.maximum(solution, 0.0) if nonnegative else solution
            matrices[mode] = updated
        if symmetric:
            shared = sum(matrices) / len(matrices)
            matrices = [shared.copy() for _ in matrices]

        rebuilt = np.zeros_like(data)
        for index in np.ndindex(*data.shape):
            rebuilt[index] = sum(
                np.prod([matrices[mode][index[mode], component] for mode in range(data.ndim)])
                for component in range(rank)
            )
        residual = float(np.linalg.norm(data - rebuilt))
        if residual <= tolerance or abs(previous - residual) <= tolerance * max(1.0, previous):
            converged = True
            break
        previous = residual

    weights = []
    components = []
    for component in range(rank):
        weight = 1.0
        vectors = []
        for mode in range(data.ndim):
            vector = matrices[mode][:, component].copy()
            norm = float(np.linalg.norm(vector))
            if norm != 0:
                vector /= norm
                weight *= norm
            vectors.append(tuple(float(value) for value in vector))
        weights.append(weight)
        components.append(tuple(vectors))
    reconstructed = _reconstruct(arr.dimensions, tuple(weights), tuple(components))
    numeric_residual = float(np.linalg.norm(data - np.asarray(reconstructed.to_sympy_array().tolist(), dtype=float)))
    return CPDecompositionResult(
        tuple(weights),
        tuple(components),
        reconstructed,
        numeric_residual,
        rank,
        converged,
        False,
        "nonnegative-symmetric-als"
        if symmetric and nonnegative
        else "symmetric-als"
        if symmetric
        else "nonnegative-als"
        if nonnegative
        else "als",
    )


def cp_decompose(
    tensor,
    rank: int | None = None,
    *,
    method: str = "auto",
    nonnegative: bool = False,
    symmetric: bool = False,
    max_iter: int = 500,
    tolerance: float = 1e-10,
    rng=None,
    restarts: int = 1,
) -> CPDecompositionResult:
    """Decompose a tensor into a sum of rank-one terms.

    Exact symbolic paths cover matrices and arbitrary-order rank-one tensors.
    Higher-order numerical decomposition uses an optional NumPy ALS backend.
    """
    arr = _as_tensor(tensor)
    method = choice(method, name="method", allowed=("auto", "exact", "numerical"))
    if arr.rank < 2:
        raise ValueError("CP decomposition requires a tensor of order at least two")
    target_rank = None if rank is None else exact_integer(rank, name="rank", minimum=0)
    iterations = exact_integer(max_iter, name="max_iter", minimum=1)
    attempts = exact_integer(restarts, name="restarts", minimum=1)
    if _is_zero(arr):
        reconstructed = TensorArray(sp.ImmutableDenseNDimArray.zeros(*arr.dimensions).tolist())
        return CPDecompositionResult((), (), reconstructed, sp.Integer(0), 0, True, True, "zero")
    rank_one = _rank_one_factors(arr)
    if rank_one is not None and (target_rank is None or target_rank == 1):
        weight, factors = rank_one
        reconstructed = _reconstruct(arr.dimensions, (weight,), (factors,))
        return CPDecompositionResult(
            (weight,), (factors,), reconstructed, sp.Integer(0), 1, True, True, "exact-rank-one"
        )
    if arr.rank == 2 and method in {"auto", "exact"}:
        result = _exact_matrix_cp(arr)
        if target_rank is not None and target_rank != result.rank:
            raise ValueError(f"matrix has exact rank {result.rank}, not requested rank {target_rank}")
        return result
    if method == "exact":
        raise NotImplementedError("exact CP decomposition is currently available for matrices and rank-one tensors")
    lower, upper = flattening_rank_bounds(arr)
    target = target_rank if target_rank is not None else lower
    if not lower <= target <= upper:
        raise ValueError(f"requested rank must lie between the certified bounds {lower} and {upper}")
    candidates = []
    for attempt in range(attempts):
        seed = rng
        if attempts > 1 and (rng is None or isinstance(rng, int)):
            seed = attempt if rng is None else rng + attempt
        candidate = _numeric_cp(
            arr,
            target,
            symmetric=symmetric,
            nonnegative=nonnegative,
            max_iter=iterations,
            tolerance=tolerance,
            rng=seed,
        )
        candidates.append(candidate)
        if candidate.converged and float(candidate.residual) <= tolerance:
            break
    return min(candidates, key=lambda result: float(result.residual))


def tensor_rank(tensor, *, method: str = "auto", tolerance: float = 1e-10, rng=None) -> TensorRankResult:
    """Return certified CP-rank information for ``tensor``.

    A numerical decomposition can tighten the upper bound, but never turns a
    bound into an exact rank unless the lower and upper certificates agree.
    """
    arr = _as_tensor(tensor)
    method = choice(method, name="method", allowed=("auto", "exact", "numerical"))
    lower, upper = flattening_rank_bounds(arr)
    certificates = ["matrix-flattening lower bound", "basis-slice upper bound"]
    if lower == upper:
        decomposition = None
        if arr.rank == 2 or lower <= 1:
            decomposition = cp_decompose(arr, rank=lower, method="auto", tolerance=tolerance, rng=rng)
        return TensorRankResult(lower, lower, upper, True, decomposition, tuple(certificates), "certified-bounds")
    if method == "exact":
        return TensorRankResult(None, lower, upper, False, None, tuple(certificates), "flattenings")
    decomposition = None
    if method == "numerical":
        try:
            candidate = cp_decompose(arr, rank=lower, method="numerical", tolerance=tolerance, rng=rng)
        except (ImportError, ValueError):
            candidate = None
        if candidate is not None and candidate.converged and float(candidate.residual) <= tolerance:
            upper = min(upper, candidate.rank)
            decomposition = candidate
            certificates.append("numerical CP upper bound")
    exact = lower == upper
    return TensorRankResult(lower if exact else None, lower, upper, exact, decomposition, tuple(certificates), method)


def _is_symmetric(arr: TensorArray) -> bool:
    if len(set(arr.dimensions)) != 1:
        return False
    for mode in range(1, arr.rank):
        for index in _indices(arr.dimensions):
            swapped = list(index)
            swapped[0], swapped[mode] = swapped[mode], swapped[0]
            if sp.simplify(arr.component(index) - arr.component(tuple(swapped))) != 0:
                return False
    return True


def _proportional(vector, reference):
    ratio = None
    for value, base in zip(vector, reference, strict=True):
        value = sp.sympify(value)
        base = sp.sympify(base)
        if base == 0:
            if value != 0:
                return None
            continue
        current = sp.simplify(value / base)
        if ratio is None:
            ratio = current
        elif sp.simplify(current - ratio) != 0:
            return None
    return sp.Integer(0) if ratio is None else ratio


def _symmetric_matrix_terms(matrix: sp.Matrix):
    if matrix.rows == 0:
        return []
    if matrix != matrix.T:
        raise ValueError("Waring decomposition requires a symmetric tensor")
    if matrix == sp.zeros(*matrix.shape):
        return []
    n = matrix.rows
    for i in range(n):
        if matrix[i, i] != 0:
            weight = sp.simplify(matrix[i, i])
            vector = [sp.simplify(matrix[j, i] / weight) for j in range(n)]
            residual = sp.simplify(matrix - weight * sp.Matrix(vector) * sp.Matrix(vector).T)
            return [(weight, tuple(vector)), *_symmetric_matrix_terms(residual)]
    for i in range(n):
        for j in range(i + 1, n):
            if matrix[i, j] != 0:
                value = sp.simplify(matrix[i, j])
                plus = [sp.Integer(0)] * n
                minus = [sp.Integer(0)] * n
                plus[i] = plus[j] = sp.Integer(1)
                minus[i], minus[j] = sp.Integer(1), sp.Integer(-1)
                residual = sp.simplify(
                    matrix
                    - value / 2 * sp.Matrix(plus) * sp.Matrix(plus).T
                    + value / 2 * sp.Matrix(minus) * sp.Matrix(minus).T
                )
                return [
                    (value / 2, tuple(plus)),
                    (-value / 2, tuple(minus)),
                    *_symmetric_matrix_terms(residual),
                ]
    return []


def waring_decompose(
    tensor,
    rank: int | None = None,
    *,
    method: str = "auto",
    max_iter: int = 500,
    tolerance: float = 1e-10,
    rng=None,
) -> CPDecompositionResult:
    """Return a symmetric CP/Waring decomposition of a symmetric tensor."""
    arr = _as_tensor(tensor)
    method = choice(method, name="method", allowed=("auto", "exact", "numerical"))
    target_rank = None if rank is None else exact_integer(rank, name="rank", minimum=0)
    iterations = exact_integer(max_iter, name="max_iter", minimum=1)
    if not _is_symmetric(arr):
        raise ValueError("Waring decomposition requires a symmetric tensor")
    if _is_zero(arr):
        return cp_decompose(arr, rank=0)
    rank_one = _rank_one_factors(arr)
    if rank_one is not None:
        weight, factors = rank_one
        reference = factors[0]
        for vector in factors[1:]:
            scale = _proportional(vector, reference)
            if scale is None:
                break
            weight = sp.simplify(weight * scale)
        else:
            symmetric_factors = tuple(reference for _ in range(arr.rank))
            reconstructed = _reconstruct(arr.dimensions, (weight,), (symmetric_factors,))
            if _exact_residual(arr, reconstructed) == 0:
                return CPDecompositionResult(
                    (weight,),
                    (symmetric_factors,),
                    reconstructed,
                    sp.Integer(0),
                    1,
                    True,
                    True,
                    "exact-waring-rank-one",
                )
    if arr.rank == 2 and method in {"auto", "exact"}:
        matrix = grouped_flatten(arr, (0,), (1,))
        terms = _symmetric_matrix_terms(matrix)
        weights = tuple(sp.simplify(weight) for weight, _ in terms)
        factors = tuple((vector, vector) for _, vector in terms)
        reconstructed = _reconstruct(arr.dimensions, weights, factors)
        return CPDecompositionResult(
            weights,
            factors,
            reconstructed,
            _exact_residual(arr, reconstructed),
            len(terms),
            True,
            True,
            "exact-symmetric-matrix",
        )
    if method == "exact":
        raise NotImplementedError("exact higher-order Waring decomposition is currently limited to rank-one tensors")
    lower, upper = flattening_rank_bounds(arr)
    target = lower if target_rank is None else target_rank
    if not lower <= target <= upper:
        raise ValueError(f"requested rank must lie between the certified bounds {lower} and {upper}")
    return _numeric_cp(
        arr,
        target,
        symmetric=True,
        nonnegative=False,
        max_iter=iterations,
        tolerance=tolerance,
        rng=rng,
    )


def symmetric_rank(tensor, *, method: str = "auto", tolerance: float = 1e-10, rng=None) -> TensorRankResult:
    """Return certified symmetric-rank information where currently available."""
    arr = _as_tensor(tensor)
    method = choice(method, name="method", allowed=("auto", "exact", "numerical"))
    if not _is_symmetric(arr):
        raise ValueError("symmetric rank requires a symmetric tensor")
    if arr.rank == 2:
        rank = int(grouped_flatten(arr, (0,), (1,)).rank())
        decomposition = waring_decompose(arr, method="exact")
        if decomposition.rank != rank:
            decomposition = None
        return TensorRankResult(rank, rank, rank, True, decomposition, ("symmetric matrix rank",), "matrix")
    ordinary = tensor_rank(arr, method="exact", tolerance=tolerance, rng=rng)
    if ordinary.exact and ordinary.rank in {0, 1}:
        decomposition = waring_decompose(arr, rank=ordinary.rank, method="exact")
        return TensorRankResult(
            ordinary.rank,
            ordinary.rank,
            ordinary.rank,
            True,
            decomposition,
            ("symmetric rank-one certificate",),
            "exact-rank-one",
        )
    decomposition = None
    upper = ordinary.upper_bound
    if method == "numerical":
        try:
            candidate = waring_decompose(
                arr, rank=ordinary.lower_bound, method="numerical", tolerance=tolerance, rng=rng
            )
        except (ImportError, ValueError):
            candidate = None
        if candidate is not None and candidate.converged and float(candidate.residual) <= tolerance:
            upper = min(upper, candidate.rank)
            decomposition = candidate
    exact = ordinary.lower_bound == upper
    return TensorRankResult(
        ordinary.lower_bound if exact else None,
        ordinary.lower_bound,
        upper,
        exact,
        decomposition,
        ("ordinary CP-rank lower bound", "symmetric basis upper bound"),
        method,
    )


@dataclass(frozen=True, slots=True)
class CPIdentifiabilityResult:
    """Generic essential-uniqueness certificate for a CP decomposition."""

    identifiable: bool | None
    rank: int
    kruskal_ranks: tuple[int, ...]
    lhs: int
    threshold: int
    certified: bool
    reason: str


def generic_cp_identifiability(shape, rank: int) -> CPIdentifiabilityResult:
    """Apply the generic Kruskal criterion for essential CP uniqueness.

    For generic factor matrices the Kruskal rank in mode ``i`` is
    ``min(shape[i], rank)``.  The criterion ``sum k_i >= 2r + d - 1`` is
    sufficient, not necessary; failure therefore returns ``None`` rather than
    incorrectly asserting non-identifiability.
    """
    dims = exact_shape(shape, minimum_axes=1)
    target = exact_integer(rank, name="rank", minimum=1)
    if len(dims) < 3:
        return CPIdentifiabilityResult(
            None,
            target,
            tuple(min(dim, target) for dim in dims),
            0,
            0,
            False,
            "Kruskal essential-uniqueness certification requires at least three modes",
        )
    kruskal = tuple(min(dim, target) for dim in dims)
    lhs = sum(kruskal)
    threshold = 2 * target + len(dims) - 1
    if lhs >= threshold:
        return CPIdentifiabilityResult(
            True,
            target,
            kruskal,
            lhs,
            threshold,
            True,
            "generic Kruskal ranks satisfy the essential-uniqueness inequality",
        )
    return CPIdentifiabilityResult(
        None,
        target,
        kruskal,
        lhs,
        threshold,
        False,
        "Kruskal's sufficient inequality does not certify uniqueness",
    )
