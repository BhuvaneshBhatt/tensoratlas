"""Architectural layer tags used by TensorAtlas boundary objects."""

from __future__ import annotations

from enum import Enum


class LayerKind(str, Enum):
    SEMANTIC = "semantic"
    NORMALIZED = "normalized"
    REALIZED = "realized"
    PIPELINE = "pipeline"
    COMPATIBILITY = "compatibility"
