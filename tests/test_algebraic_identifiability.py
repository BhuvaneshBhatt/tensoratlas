import sympy as sp

from tensoratlas.algebraic import (
    generic_cp_identifiability,
    secant_expected_dimension,
    secant_parameterization,
    secant_variety,
)


def test_secant_parameterization_is_sum_of_rank_one_terms():
    parameterization = secant_parameterization((2, 2, 2), 2)
    assert parameterization.shape == (2, 2, 2)
    assert len(parameterization.mapping) == 8
    assert len(parameterization.parameters) == 3  # weights + two component groups
    x000 = parameterization.coordinates.component((0, 0, 0))
    assert sp.Poly(parameterization.mapping[x000]).total_degree() == 4


def test_secant_expected_dimension_respects_ambient_dimension():
    assert secant_expected_dimension((2, 2, 2), 2) == 7
    assert secant_expected_dimension((3, 3, 3), 2) == 13


def test_secant_variety_does_not_claim_flattening_minors_are_complete_ideal():
    variety = secant_variety((3, 3, 3), 2)
    assert variety.equations == ()
    assert variety.parameterization is not None


def test_generic_kruskal_certifies_binary_three_way_rank_two():
    result = generic_cp_identifiability((2, 2, 2), 2)
    assert result.identifiable is True
    assert result.certified is True
    assert result.kruskal_ranks == (2, 2, 2)
    assert result.lhs == result.threshold == 6


def test_generic_kruskal_failure_is_inconclusive_not_false():
    result = generic_cp_identifiability((2, 2, 2), 3)
    assert result.identifiable is None
    assert result.certified is False
