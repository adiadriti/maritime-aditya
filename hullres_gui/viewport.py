"""Thin backward-compatibility facade re-exporting Viewport and Entity from hullres_gui.scene."""

from __future__ import annotations

from .scene import Entity, Viewport
from .scene.viewport import HULL_COLORS, ROLE_COLORS, V

__all__ = ["Viewport", "Entity"]
