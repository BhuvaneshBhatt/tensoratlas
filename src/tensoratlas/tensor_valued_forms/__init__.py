"""Deprecated compatibility facade for tensor-valued forms.

Use ``tensoratlas.semantics.forms`` for declarations and
``tensoratlas.realizations.tensor_valued_forms`` / ``forms_cartan`` for concrete
component workflows.
"""

from tensoratlas._compat import warn_legacy_import

warn_legacy_import("tensoratlas.tensor_valued_forms", "tensoratlas.realizations.tensor_valued_forms")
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
from tensoratlas.realizations.tensor_valued_forms import (
    TensorValuedForm,
    exterior_derivative_tvform,
    wedge_tensor_valued_forms,
)

__all__ = [
    "TensorValuedForm",
    "exterior_derivative_tvform",
    "wedge_tensor_valued_forms",
    "solder_form",
    "connection_form",
    "compose_endomorphism_forms",
    "curvature_form",
    "torsion_form",
    "cartan_first_equation",
    "cartan_second_equation",
    "gauge_curvature",
]
