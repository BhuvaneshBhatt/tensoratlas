"""Deprecated compatibility facade for component/frame realizations."""

from tensoratlas._compat import warn_legacy_import

warn_legacy_import("tensoratlas.core.components", "tensoratlas.realizations.components")
from tensoratlas.realizations.components import *  # noqa: F401,F403
