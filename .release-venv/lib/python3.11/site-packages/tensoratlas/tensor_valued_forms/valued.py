"""Compatibility shim for component-valued tensor forms."""

from tensoratlas._compat import warn_legacy_import

warn_legacy_import("tensoratlas.tensor_valued_forms.valued", "tensoratlas.realizations.tensor_valued_forms")
from tensoratlas.realizations.tensor_valued_forms import *
