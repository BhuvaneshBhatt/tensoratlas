"""Deprecated compatibility facade for coordinate vector calculus realizations."""

from tensoratlas._compat import warn_legacy_import

warn_legacy_import("tensoratlas.core.vector_calculus", "tensoratlas.realizations.vector_calculus")
from tensoratlas.realizations.vector_calculus import *  # noqa: F401,F403
