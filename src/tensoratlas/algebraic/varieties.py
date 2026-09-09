"""Algebraic varieties attached to finite-dimensional tensor spaces."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product

import sympy as sp

from tensoratlas.core.symbolic_arrays import TensorArray

from ._validation import exact_axes, exact_integer, exact_shape


def _validate_shape(shape) -> tuple[int, ...]:
    return exact_shape(shape, minimum_axes=2)


def _coordinate_name(prefix: str, index: tuple[int, ...]) -> str:
    return prefix + "_" + "_".join(str(i) for i in index)


def tensor_coordinates(shape, *, prefix: str = "x") -> TensorArray:
    """Return a symbolic coordinate tensor with the requested shape."""
    dims = _validate_shape(shape)
    values = [sp.Symbol(_coordinate_name(prefix, index)) for index in product(*(range(d) for d in dims))]
    return TensorArray(sp.ImmutableDenseNDimArray(values, dims).tolist())


def grouped_flatten(tensor, row_axes, col_axes=None) -> sp.Matrix:
    """Flatten tensor axes into matrix row and column groups.

    The axis groups must form a partition of all tensor axes.  If ``col_axes``
    is omitted, it is taken to be the complement of ``row_axes``.
    """
    arr = tensor if isinstance(tensor, TensorArray) else TensorArray(tensor)
    rows = exact_axes(row_axes, name="row axis")
    all_axes = tuple(range(arr.rank))
    if len(set(rows)) != len(rows) or any(axis not in all_axes for axis in rows):
        raise ValueError("row_axes must contain distinct valid tensor axes")
    if col_axes is None:
        cols = tuple(axis for axis in all_axes if axis not in rows)
    else:
        cols = exact_axes(col_axes, name="column axis")
    if len(set(cols)) != len(cols) or any(axis not in all_axes for axis in cols):
        raise ValueError("col_axes must contain distinct valid tensor axes")
    if set(rows) & set(cols) or set(rows) | set(cols) != set(all_axes):
        raise ValueError("row_axes and col_axes must partition all tensor axes")
    if not rows or not cols:
        raise ValueError("both flattening axis groups must be nonempty")

    row_keys = tuple(product(*(range(arr.dimensions[a]) for a in rows)))
    col_keys = tuple(product(*(range(arr.dimensions[a]) for a in cols)))

    def entry(row_key, col_key):
        key = [0] * arr.rank
        for axis, value in zip(rows, row_key, strict=True):
            key[axis] = value
        for axis, value in zip(cols, col_key, strict=True):
            key[axis] = value
        return arr.component(tuple(key))

    return sp.Matrix([[entry(row_key, col_key) for col_key in col_keys] for row_key in row_keys])


def determinantal_minors(matrix, *, max_rank: int) -> tuple[sp.Expr, ...]:
    """Return minors imposing ``rank(matrix) <= max_rank``."""
    mat = sp.Matrix(matrix)
    rank = exact_integer(max_rank, name="max_rank", minimum=0)
    size = rank + 1
    if size > min(mat.rows, mat.cols):
        return ()
    equations = []
    for row_ids in combinations(range(mat.rows), size):
        for col_ids in combinations(range(mat.cols), size):
            equations.append(sp.expand(mat.extract(row_ids, col_ids).det()))
    return tuple(equations)


def flattening_constraints(tensor, row_axes, col_axes=None, *, max_rank: int = 1) -> tuple[sp.Expr, ...]:
    """Return determinantal equations for a grouped tensor flattening."""
    return determinantal_minors(grouped_flatten(tensor, row_axes, col_axes), max_rank=max_rank)


def _canonical_polynomial(expr: sp.Expr) -> sp.Expr:
    expanded = sp.expand(expr)
    if expanded == 0:
        return expanded
    poly = sp.Poly(expanded, *sorted(expanded.free_symbols, key=str))
    lead = poly.LC()
    if lead.could_extract_minus_sign():
        expanded = -expanded
    return sp.expand(expanded)


def segre_equations(shape, *, coordinates: TensorArray | None = None, prefix: str = "x") -> tuple[sp.Expr, ...]:
    """Return quadratic equations defining the Segre rank-one tensor variety.

    Equations are collected from all unique nontrivial bipartition
    flattenings and deduplicated up to sign.
    """
    dims = _validate_shape(shape)
    coords = coordinates or tensor_coordinates(dims, prefix=prefix)
    if coords.dimensions != dims:
        raise ValueError("coordinate tensor shape does not match shape")
    equations: dict[str, sp.Expr] = {}
    axes = tuple(range(len(dims)))
    for width in range(1, len(axes)):
        for rows in combinations(axes, width):
            cols = tuple(axis for axis in axes if axis not in rows)
            if rows > cols:
                continue
            for equation in flattening_constraints(coords, rows, cols, max_rank=1):
                normalized = _canonical_polynomial(equation)
                equations[sp.srepr(normalized)] = normalized
    return tuple(sorted(equations.values(), key=sp.default_sort_key))


@dataclass(frozen=True, slots=True)
class TensorConstraintResult:
    """Polynomial constraints that bound tensor rank."""

    equations: tuple[sp.Expr, ...]
    necessary: bool
    sufficient: bool
    source: str


def tensor_rank_constraints(
    shape,
    *,
    max_rank: int,
    coordinates: TensorArray | None = None,
    prefix: str = "x",
) -> TensorConstraintResult:
    """Collect flattening-minor constraints for tensors of bounded CP rank.

    For rank one these are the Segre equations and are sufficient.  For
    higher rank the minors are generally necessary but not sufficient.
    """
    dims = _validate_shape(shape)
    rank = exact_integer(max_rank, name="max_rank", minimum=0)
    coords = coordinates or tensor_coordinates(dims, prefix=prefix)
    if coords.dimensions != dims:
        raise ValueError("coordinate tensor shape does not match shape")
    equations: dict[str, sp.Expr] = {}
    axes = tuple(range(len(dims)))
    for width in range(1, len(axes)):
        for rows in combinations(axes, width):
            cols = tuple(axis for axis in axes if axis not in rows)
            if rows > cols:
                continue
            for equation in flattening_constraints(coords, rows, cols, max_rank=rank):
                normalized = _canonical_polynomial(equation)
                equations[sp.srepr(normalized)] = normalized
    values = tuple(sorted(equations.values(), key=sp.default_sort_key))
    return TensorConstraintResult(values, True, rank <= 1, "flattening-minors")


@dataclass(frozen=True, slots=True)
class TensorParameterization:
    """Polynomial parameterization of a tensor variety."""

    shape: tuple[int, ...]
    coordinates: TensorArray
    parameters: tuple[tuple[sp.Symbol, ...], ...]
    mapping: dict[sp.Symbol, sp.Expr]


@dataclass(frozen=True, slots=True)
class TensorVariety:
    """Polynomial equations and parameterization for a tensor variety."""

    shape: tuple[int, ...]
    coordinates: TensorArray
    equations: tuple[sp.Expr, ...]
    parameterization: TensorParameterization | None = None


def segre_parameterization(
    shape, *, coordinate_prefix: str = "x", parameter_prefix: str = "a"
) -> TensorParameterization:
    """Return the standard rank-one Segre parameterization."""
    dims = _validate_shape(shape)
    coords = tensor_coordinates(dims, prefix=coordinate_prefix)
    factors = tuple(
        tuple(sp.Symbol(f"{parameter_prefix}{axis}_{i}") for i in range(dim)) for axis, dim in enumerate(dims)
    )
    mapping = {}
    for index in product(*(range(dim) for dim in dims)):
        coordinate = coords.component(index)
        mapping[coordinate] = sp.prod(factors[axis][value] for axis, value in enumerate(index))
    return TensorParameterization(dims, coords, factors, mapping)


def segre_variety(shape, *, coordinate_prefix: str = "x", parameter_prefix: str = "a") -> TensorVariety:
    """Return the Segre variety of rank-one tensors of the requested shape."""
    parameterization = segre_parameterization(
        shape,
        coordinate_prefix=coordinate_prefix,
        parameter_prefix=parameter_prefix,
    )
    equations = segre_equations(shape, coordinates=parameterization.coordinates)
    return TensorVariety(parameterization.shape, parameterization.coordinates, equations, parameterization)


def _symmetric_equations(coordinates: TensorArray) -> tuple[sp.Expr, ...]:
    equations: dict[str, sp.Expr] = {}
    for mode in range(1, coordinates.rank):
        for index in product(*(range(dim) for dim in coordinates.dimensions)):
            swapped = list(index)
            swapped[0], swapped[mode] = swapped[mode], swapped[0]
            equation = _canonical_polynomial(coordinates.component(index) - coordinates.component(tuple(swapped)))
            if equation != 0:
                equations[sp.srepr(equation)] = equation
    return tuple(sorted(equations.values(), key=sp.default_sort_key))


def veronese_parameterization(
    dimension: int,
    degree: int,
    *,
    coordinate_prefix: str = "x",
    parameter_prefix: str = "a",
) -> TensorParameterization:
    """Return the symmetric rank-one tensor (Veronese) parameterization."""
    dim = exact_integer(dimension, name="dimension", minimum=1)
    order = exact_integer(degree, name="degree", minimum=2)
    shape = (dim,) * order
    coords = tensor_coordinates(shape, prefix=coordinate_prefix)
    vector = tuple(sp.Symbol(f"{parameter_prefix}_{i}") for i in range(dim))
    mapping = {
        coords.component(index): sp.prod(vector[i] for i in index) for index in product(*(range(dim) for dim in shape))
    }
    return TensorParameterization(shape, coords, (vector,), mapping)


def veronese_equations(
    dimension: int,
    degree: int,
    *,
    coordinates: TensorArray | None = None,
    prefix: str = "x",
) -> tuple[sp.Expr, ...]:
    """Return equations for symmetric rank-one tensors in full tensor coordinates."""
    dim = exact_integer(dimension, name="dimension", minimum=1)
    order = exact_integer(degree, name="degree", minimum=2)
    shape = (dim,) * order
    coords = coordinates or tensor_coordinates(shape, prefix=prefix)
    if coords.dimensions != shape:
        raise ValueError("coordinate tensor shape does not match Veronese shape")
    equations = (*_symmetric_equations(coords), *segre_equations(shape, coordinates=coords))
    unique = {_canonical_polynomial(eq): None for eq in equations if eq != 0}
    return tuple(sorted(unique, key=sp.default_sort_key))


def veronese_variety(
    dimension: int,
    degree: int,
    *,
    coordinate_prefix: str = "x",
    parameter_prefix: str = "a",
) -> TensorVariety:
    """Return the Veronese variety represented as symmetric rank-one tensors."""
    parameterization = veronese_parameterization(
        dimension,
        degree,
        coordinate_prefix=coordinate_prefix,
        parameter_prefix=parameter_prefix,
    )
    equations = veronese_equations(dimension, degree, coordinates=parameterization.coordinates)
    return TensorVariety(
        parameterization.shape,
        parameterization.coordinates,
        equations,
        parameterization,
    )


def secant_parameterization(
    shape,
    components: int,
    *,
    coordinate_prefix: str = "x",
    parameter_prefix: str = "a",
    weight_prefix: str = "w",
) -> TensorParameterization:
    """Return the affine rank-``components`` secant parameterization of Segre.

    The map is ``sum_h w_h (a[h,0] tensor ... tensor a[h,d-1])``.
    No stochastic normalization is imposed here; statistical normalization
    belongs to the consuming statistics layer.
    """
    dims = _validate_shape(shape)
    rank = exact_integer(components, name="components", minimum=1)
    if rank < 1:
        raise ValueError("components must be positive")
    coords = tensor_coordinates(dims, prefix=coordinate_prefix)
    weights = tuple(sp.Symbol(f"{weight_prefix}_{h}") for h in range(rank))
    factors = tuple(
        tuple(sp.Symbol(f"{parameter_prefix}{h}_{axis}_{i}") for axis, dim in enumerate(dims) for i in range(dim))
        for h in range(rank)
    )
    # Keep parameter groups structurally meaningful: weights first, then each component.
    groups = (weights, *factors)
    mapping: dict[sp.Symbol, sp.Expr] = {}
    offsets = tuple(sum(dims[:axis]) for axis in range(len(dims)))
    for index in product(*(range(dim) for dim in dims)):
        terms = []
        for h in range(rank):
            component = sp.prod(factors[h][offsets[axis] + index[axis]] for axis in range(len(dims)))
            terms.append(weights[h] * component)
        mapping[coords.component(index)] = sp.expand(sum(terms))
    return TensorParameterization(dims, coords, groups, mapping)


def secant_expected_dimension(shape, components: int, *, projective: bool = True) -> int:
    """Return the expected dimension of the Segre secant variety."""
    dims = _validate_shape(shape)
    rank = exact_integer(components, name="components", minimum=1)
    if rank < 1:
        raise ValueError("components must be positive")
    ambient_projective = int(sp.prod(dims)) - 1
    segre_projective = sum(dim - 1 for dim in dims)
    projective_dim = min(rank * (segre_projective + 1) - 1, ambient_projective)
    return projective_dim if projective else projective_dim + 1


def secant_variety(
    shape,
    components: int,
    *,
    coordinate_prefix: str = "x",
    parameter_prefix: str = "a",
    weight_prefix: str = "w",
) -> TensorVariety:
    """Return a parametrically represented Segre secant variety.

    General secant ideals are intentionally not guessed from flattening minors;
    ``equations`` is empty unless a complete defining ideal is known elsewhere.
    """
    parameterization = secant_parameterization(
        shape,
        components,
        coordinate_prefix=coordinate_prefix,
        parameter_prefix=parameter_prefix,
        weight_prefix=weight_prefix,
    )
    return TensorVariety(
        parameterization.shape,
        parameterization.coordinates,
        (),
        parameterization,
    )
