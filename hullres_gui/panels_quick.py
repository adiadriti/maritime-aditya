"""Backward-compatible facade for the Tow tank (QuickStart) panel."""

from __future__ import annotations

from .panels.tow_tank import CURVE, SEQUENCE, SINGLE, QuickStartPanel, TowTankPanel

__all__ = ["TowTankPanel", "QuickStartPanel", "SINGLE", "CURVE", "SEQUENCE"]
