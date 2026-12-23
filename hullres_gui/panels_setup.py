"""Backward-compatible facade for Geometry, Waterline, Domain & BOI, and Boundaries panels."""

from __future__ import annotations

from .panels.boundaries import BoundariesPanel
from .panels.domain import DomainPanel
from .panels.geometry import GeometryPanel
from .panels.waterline import WaterlinePanel

__all__ = ["GeometryPanel", "WaterlinePanel", "DomainPanel", "BoundariesPanel"]
