"""Compatibility shim for Cartan tensor-valued-form helpers."""

from tensoratlas._compat import warn_legacy_import

warn_legacy_import("tensoratlas.tensor_valued_forms.cartan", "tensoratlas.realizations.forms_cartan")
from tensoratlas.realizations.forms_cartan import *
