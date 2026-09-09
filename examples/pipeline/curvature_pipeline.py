"""Coordinate metric -> canonical differential-geometry realization adapters."""

import sympy as sp

from tensoratlas.api.realizations import realize_christoffel, realize_scalar_curvature

r, theta = sp.symbols("r theta", positive=True)
metric = sp.diag(1, r**2)
Gamma = realize_christoffel(metric, (r, theta))
R = realize_scalar_curvature(metric, (r, theta))
print(Gamma.standardized_metadata())
print(sp.simplify(R.components))
