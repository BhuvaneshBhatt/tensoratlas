"""Baseline Clifford ontology -> Fierz normalization -> explicit matrices."""

import sympy as sp

from tensoratlas.api.normalization import reduce_fierz_identities
from tensoratlas.api.realizations import realize_gamma_matrices
from tensoratlas.api.semantics import clifford_algebra

clifford = clifford_algebra(2, (2, 0, 0))
normalized = reduce_fierz_identities(sp.Symbol("psi_bar_phi"), dimension=2)
gammas = realize_gamma_matrices(clifford)
print(normalized.provenance)
print(gammas[0].matrix)
