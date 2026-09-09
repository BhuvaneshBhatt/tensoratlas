"""Curated stable realization API."""

from tensoratlas.realizations import *
from tensoratlas.realizations.clifford_matrices import gamma_matrix_representation, realize_gamma_matrices
from tensoratlas.realizations.components import Basis, Coframe, ComponentTensor, CoordinateSystem
from tensoratlas.realizations.coordinate_charts import CoordinateChart, get_chart, list_charts
from tensoratlas.realizations.differential_geometry import (
    realize_christoffel,
    realize_ricci,
    realize_riemann,
    realize_scalar_curvature,
)
from tensoratlas.realizations.forms_cartan import (
    cartan_first_equation,
    cartan_second_equation,
    compose_endomorphism_forms,
    connection_form,
    curvature_form,
    gauge_curvature,
    solder_form,
    torsion_form,
)
from tensoratlas.realizations.tensor_arrays import *  # noqa: F401,F403
from tensoratlas.realizations.tensor_valued_forms import (
    TensorValuedForm,
    exterior_derivative_tvform,
    wedge_tensor_valued_forms,
)
from tensoratlas.realizations.vector_calculus import curl as coordinate_curl
from tensoratlas.realizations.vector_calculus import divergence as coordinate_divergence
from tensoratlas.realizations.vector_calculus import gradient as coordinate_gradient
from tensoratlas.realizations.vector_calculus import hessian as coordinate_hessian
from tensoratlas.realizations.vector_calculus import laplacian as coordinate_laplacian
