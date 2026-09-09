"""Compatibility facade for algebraic normalization.

The implementation lives in :mod:`tensoratlas.normalization.algebraic`.
"""

from __future__ import annotations

from .normalization import algebraic as _algebraic
from .normalization.algebraic import *  # noqa: F401,F403

__all__ = [name for name in vars(_algebraic) if not name.startswith("_")]
