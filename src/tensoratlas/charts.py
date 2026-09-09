"""Coordinate-chart public facade.

Chart declarations belong to :mod:`tensoratlas.semantics.charts`; coordinate
geometry and numerical chart operations are implemented by
:mod:`tensoratlas.realizations.coordinate_charts`.
"""

from __future__ import annotations

from .realizations import coordinate_charts as _coordinate_charts
from .realizations.coordinate_charts import *  # noqa: F401,F403

__all__ = [name for name in vars(_coordinate_charts) if not name.startswith("_")]
