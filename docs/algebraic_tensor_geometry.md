# Algebraic tensor geometry

`tensoratlas.algebraic` contains finite-dimensional tensor varieties, rank certificates, and decompositions. It is separate from the root `tensor_rank()` helper: the root helper reports tensor **order**, while `tensoratlas.algebraic.tensor_rank()` reports CP-rank information in a structured result.

## Rank-one varieties

`segre_variety(shape)` represents ordinary rank-one tensors. `veronese_variety(dimension, degree)` represents symmetric rank-one tensors in full tensor coordinates. Its equations combine tensor symmetry with the Segre rank-one equations, and its parameterization uses one shared factor vector across every mode.

## Rank information

`flattening_rank_bounds(tensor)` returns a certified lower bound from matrix flattenings and a constructive upper bound. `tensor_rank(tensor)` returns `TensorRankResult`; when the certificates do not meet, `rank` is `None` rather than an unsupported exact value.

## Decomposition

`cp_decompose()` has exact paths for matrices and arbitrary-order rank-one tensors. Higher-order numerical CP uses the optional NumPy ALS backend from `tensoratlas[decomposition]` when requested. Decomposition methods are explicit: `method="auto"`, `"exact"`, or `"numerical"`; unknown method names are rejected. `waring_decompose()` provides symmetric CP/Waring decomposition, with exact paths for symmetric matrices and symmetric rank-one tensors. `symmetric_rank()` follows the same certification rule as ordinary CP rank.

## Secant varieties and generic uniqueness

`secant_parameterization(shape, components)` represents sums of Segre rank-one tensors. `secant_expected_dimension()` reports the standard expected projective dimension, capped by the ambient tensor space. `secant_variety()` deliberately exposes a parameterized variety without pretending that flattening minors form a complete higher-secant ideal.

`generic_cp_identifiability(shape, rank)` applies the generic Kruskal essential-uniqueness criterion. Passing the criterion is a certificate of uniqueness up to component permutation and the usual CP scalings. Failing the sufficient inequality is reported as inconclusive, not as a proof of non-identifiability.

## Nonnegative CP decomposition

`cp_decompose(..., nonnegative=True)` constrains the numerical ALS factors to the nonnegative orthant. This is intended for downstream tensor-statistics applications such as probability and count tensors where sign-canceling CP factors are not semantically admissible.

```python
from tensoratlas.algebraic import cp_decompose

result = cp_decompose(
    tensor,
    rank=2,
    method="numerical",
    nonnegative=True,
    restarts=8,
    rng=1,
)
```

The solver uses nonnegative initialization and projected alternating least squares. `restarts` is an explicit bounded optimization control; the returned candidate is the attempted decomposition with smallest residual, and an early exact-to-tolerance fit stops the restart loop. Nonnegative numerical decomposition is still a numerical upper-bound construction, not an exact CP-rank certificate.


## Exact discrete input contracts

Algebraic tensor geometry treats dimensions, axes, ranks, degrees, component counts, iteration limits, and restart counts as exact discrete inputs. Python integers and exact SymPy integers are accepted. Floating-point values such as `2.0`, fractional values, Booleans, and unresolved symbolic integers are rejected instead of being truncated or rounded. This rule applies consistently to Segre/Veronese/secant geometry, flattening constraints, CP/Waring decomposition controls, and Kruskal identifiability certificates.


## Minimal exact example

```python
from tensoratlas.algebraic import segre_equations, segre_parameterization

parameterization = segre_parameterization((2, 2))
equations = segre_equations((2, 2))
assert all(eq.subs(parameterization.mapping).expand() == 0 for eq in equations)
```

A runnable version is available as `examples/algebraic_tensor_geometry.py`.
