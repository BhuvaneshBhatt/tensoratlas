"""Symbolic Clifford-basis Fierz normalization helpers."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True, slots=True, order=True)
class CliffordBasisElement:
    """One antisymmetrized gamma-basis element."""

    grade: int
    indices: tuple[object, ...]
    label: str


@dataclass(frozen=True, slots=True)
class CliffordFierzBasis:
    """Complete formal antisymmetrized Clifford basis used for Fierz expansions."""

    dimension: int
    elements: tuple[CliffordBasisElement, ...]
    spinor_dimension: int | None = None


@dataclass(frozen=True, slots=True)
class FierzExpansion:
    left_spinor: object
    right_spinor: object
    basis: CliffordFierzBasis
    terms: tuple[tuple[object, CliffordBasisElement], ...]


@dataclass(frozen=True, slots=True)
class FierzRearrangement:
    bilinear_left: object
    bilinear_right: object
    expansion: FierzExpansion


def clifford_fierz_basis(
    dimension: int, *, labels: tuple[object, ...] | None = None, spinor_dimension: int | None = None
) -> CliffordFierzBasis:
    if dimension <= 0:
        raise ValueError("Clifford dimension must be positive.")
    if labels is None:
        labels = tuple(range(dimension))
    if len(labels) != dimension:
        raise ValueError("label count must match Clifford dimension.")
    elements: list[CliffordBasisElement] = []
    elements.append(CliffordBasisElement(0, (), "1"))
    for grade in range(1, dimension + 1):
        for combo in combinations(labels, grade):
            suffix = "".join(str(item) for item in combo)
            elements.append(CliffordBasisElement(grade, tuple(combo), f"gamma_{suffix}"))
    return CliffordFierzBasis(dimension=dimension, elements=tuple(elements), spinor_dimension=spinor_dimension)


def spinor_bilinear(left: object, gamma: CliffordBasisElement, right: object) -> tuple[str, object, str, object]:
    return ("bilinear", left, gamma.label, right)


def fierz_expand_bispinor(left_spinor: object, right_spinor: object, basis: CliffordFierzBasis) -> FierzExpansion:
    terms = tuple((spinor_bilinear(right_spinor, element, left_spinor), element) for element in basis.elements)
    return FierzExpansion(left_spinor=left_spinor, right_spinor=right_spinor, basis=basis, terms=terms)


def fierz_rearrange_scalar_product(
    left: object, right: object, middle_left: object, middle_right: object, basis: CliffordFierzBasis
) -> FierzRearrangement:
    expansion = fierz_expand_bispinor(middle_right, middle_left, basis)
    return FierzRearrangement(
        bilinear_left=(left, right), bilinear_right=(middle_left, middle_right), expansion=expansion
    )


__all__ = [
    "CliffordBasisElement",
    "CliffordFierzBasis",
    "FierzExpansion",
    "FierzRearrangement",
    "clifford_fierz_basis",
    "fierz_expand_bispinor",
    "fierz_rearrange_scalar_product",
    "spinor_bilinear",
]


def reduce_fierz_identities(expression: object, *, dimension: int, spinor_dimension: int | None = None):
    """Return a typed Fierz normalization boundary result.

    Existing gamma algebra remains authoritative; this wrapper records the formal
    Fierz basis required for subsequent matrix or symbolic realization.
    """
    from tensoratlas.normalization.expressions import NormalizedExpression

    basis = clifford_fierz_basis(dimension, spinor_dimension=spinor_dimension)
    return NormalizedExpression(expression, normal_form="fierz", provenance=(f"fierz_basis:{len(basis.elements)}",))


__all__.append("reduce_fierz_identities")
