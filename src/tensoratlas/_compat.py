"""Metadata and warnings for deprecated import paths."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal

CompatibilityStatus = Literal["compatibility", "deprecated", "removed"]


@dataclass(frozen=True, slots=True)
class CompatibilityPath:
    """Describe a historical import path and its canonical replacement."""

    legacy_path: str
    canonical_path: str
    status: CompatibilityStatus = "deprecated"
    note: str = ""


COMPATIBILITY_PATHS: tuple[CompatibilityPath, ...] = (
    CompatibilityPath(
        "tensoratlas.core.vector_calculus",
        "tensoratlas.realizations.vector_calculus",
        note="Coordinate vector calculus is implemented by the realization layer.",
    ),
    CompatibilityPath(
        "tensoratlas.core.components",
        "tensoratlas.realizations.components",
        note="Component and frame operations are implemented by the realization layer.",
    ),
    CompatibilityPath(
        "tensoratlas.tensor_valued_forms",
        "tensoratlas.realizations.tensor_valued_forms",
        note="Tensor-valued form components are implemented by the realization layer.",
    ),
    CompatibilityPath(
        "tensoratlas.tensor_valued_forms.valued",
        "tensoratlas.realizations.tensor_valued_forms",
    ),
    CompatibilityPath(
        "tensoratlas.tensor_valued_forms.cartan",
        "tensoratlas.realizations.forms_cartan",
    ),
)


def compatibility_path(path: str) -> CompatibilityPath | None:
    """Return compatibility metadata for ``path``, if registered."""
    return next((item for item in COMPATIBILITY_PATHS if item.legacy_path == path), None)


def warn_legacy_import(old: str, new: str, *, status: CompatibilityStatus | None = None) -> None:
    """Emit a deprecation warning for a historical import path."""
    item = compatibility_path(old)
    active = status or (item.status if item else "deprecated")
    if active == "deprecated":
        warnings.warn(
            f"{old} is deprecated; use {new} instead.",
            DeprecationWarning,
            stacklevel=3,
        )
    elif active == "removed":
        raise ImportError(f"{old} was removed; use {new} instead")
