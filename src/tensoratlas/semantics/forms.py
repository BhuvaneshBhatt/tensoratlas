"""Declaration-only tensor-valued form semantics.

Concrete component-valued forms live in :mod:`tensoratlas.realizations.tensor_valued_forms`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class TensorValuedFormHead:
    name: str
    degree: int
    variance: tuple[int, ...] = ()
    value_space: Any | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("tensor-valued form name must be non-empty")
        if self.degree < 0:
            raise ValueError("form degree must be nonnegative")
        if any(slot not in (-1, 1) for slot in self.variance):
            raise ValueError("variance entries must be +1 or -1")
        object.__setattr__(self, "variance", tuple(self.variance))

    @property
    def rank(self) -> int:
        return len(self.variance)


def tensor_valued_form_head(
    name: str, degree: int, variance: tuple[int, ...] = (), *, value_space: Any | None = None
) -> TensorValuedFormHead:
    return TensorValuedFormHead(name=name, degree=degree, variance=tuple(variance), value_space=value_space)


# Readable aliases for common semantic roles.
ConnectionForm = TensorValuedFormHead
CurvatureForm = TensorValuedFormHead
TorsionForm = TensorValuedFormHead
SolderForm = TensorValuedFormHead
