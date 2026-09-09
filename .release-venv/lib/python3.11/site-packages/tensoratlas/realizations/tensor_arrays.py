"""Array and component realizations for generic tensor operations."""

from __future__ import annotations

from tensoratlas.tensor_algebra import (
    array_exterior_derivative,
    array_hodge_star,
    array_transform,
    change_tensor_basis,
    change_tensor_slots,
    lower_tensor_slots,
    raise_tensor_slots,
    tensor_array,
    tensor_element,
    tensor_flatten,
    tensor_map,
    tensor_reshape,
    tensor_to_structured,
)

__all__ = [
    "array_exterior_derivative",
    "array_hodge_star",
    "array_transform",
    "change_tensor_basis",
    "change_tensor_slots",
    "lower_tensor_slots",
    "raise_tensor_slots",
    "tensor_array",
    "tensor_element",
    "tensor_flatten",
    "tensor_map",
    "tensor_reshape",
    "tensor_to_structured",
]
