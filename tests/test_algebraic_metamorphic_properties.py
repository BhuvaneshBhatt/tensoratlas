"""Metamorphic properties of algebraic tensor geometry."""

from itertools import product

import sympy as sp
from hypothesis import given, settings
from hypothesis import strategies as st

from tensoratlas.algebraic import (
    generic_cp_identifiability,
    secant_expected_dimension,
    tensor_rank,
)


def _rank_one_tensor(vectors):
    shape = tuple(len(vector) for vector in vectors)
    values = sp.MutableDenseNDimArray.zeros(*shape)
    for index in product(*(range(dim) for dim in shape)):
        values[index] = sp.prod(vectors[axis][index[axis]] for axis in range(len(shape)))
    return values


def _permute_tensor(values, permutation):
    old_shape = tuple(int(dim) for dim in values.shape)
    new_shape = tuple(old_shape[axis] for axis in permutation)
    result = sp.MutableDenseNDimArray.zeros(*new_shape)
    inverse = {old_axis: new_axis for new_axis, old_axis in enumerate(permutation)}
    for new_index in product(*(range(dim) for dim in new_shape)):
        old_index = tuple(new_index[inverse[axis]] for axis in range(len(old_shape)))
        result[new_index] = values[old_index]
    return result


@settings(max_examples=20, deadline=None)
@given(
    st.tuples(
        st.integers(min_value=1, max_value=4),
        st.integers(min_value=1, max_value=4),
    ),
    st.tuples(
        st.integers(min_value=1, max_value=4),
        st.integers(min_value=1, max_value=4),
    ),
    st.tuples(
        st.integers(min_value=1, max_value=4),
        st.integers(min_value=1, max_value=4),
    ),
    st.permutations((0, 1, 2)),
)
def test_exact_rank_one_certificate_is_axis_permutation_invariant(a, b, c, permutation):
    tensor = _rank_one_tensor((a, b, c))
    permuted = _permute_tensor(tensor, permutation)

    reference = tensor_rank(tensor.tolist(), method="exact")
    transformed = tensor_rank(permuted.tolist(), method="exact")

    assert reference.rank == transformed.rank == 1
    assert reference.exact is transformed.exact is True
    assert reference.lower_bound == transformed.lower_bound == 1
    assert reference.upper_bound == transformed.upper_bound == 1


@settings(max_examples=12, deadline=None)
@given(st.permutations((2, 3, 4)))
def test_secant_dimension_and_kruskal_certificate_are_axis_permutation_invariant(shape):
    reference_dimension = secant_expected_dimension((2, 3, 4), 2)
    reference_identifiability = generic_cp_identifiability((2, 3, 4), 2)
    transformed = generic_cp_identifiability(shape, 2)

    assert secant_expected_dimension(shape, 2) == reference_dimension
    assert transformed.identifiable == reference_identifiability.identifiable
    assert transformed.certified == reference_identifiability.certified
    assert sorted(transformed.kruskal_ranks) == sorted(reference_identifiability.kruskal_ranks)
    assert transformed.lhs == reference_identifiability.lhs
    assert transformed.threshold == reference_identifiability.threshold


def test_reciprocal_factor_rescaling_leaves_rank_one_tensor_unchanged():
    left = (sp.Integer(1), sp.Integer(2))
    middle = (sp.Integer(3), sp.Integer(5))
    right = (sp.Integer(7), sp.Integer(11))
    reference = _rank_one_tensor((left, middle, right))
    rescaled = _rank_one_tensor(
        (
            tuple(3 * value for value in left),
            tuple(value / 3 for value in middle),
            right,
        )
    )

    assert reference == rescaled
    result = tensor_rank(rescaled.tolist(), method="exact")
    assert result.rank == 1
    assert result.exact is True
