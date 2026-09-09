"""Canonical semantic facade for the baseline Clifford/spin declarations."""

from __future__ import annotations

from tensoratlas.exterior_spin_algebra import (
    CliffordAlgebraDef,
    SpinorBundleDef,
    SpinStructureDef,
    clifford_algebra,
    gamma_generators,
    spin_structure,
    spinor_bundle,
)

CliffordAlgebra = CliffordAlgebraDef
SpinStructure = SpinStructureDef
SpinorBundle = SpinorBundleDef

__all__ = [
    "CliffordAlgebra",
    "CliffordAlgebraDef",
    "SpinStructure",
    "SpinStructureDef",
    "SpinorBundle",
    "SpinorBundleDef",
    "clifford_algebra",
    "gamma_generators",
    "spin_structure",
    "spinor_bundle",
]
