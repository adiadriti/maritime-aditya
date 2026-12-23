"""Backward-compatible facade for ResultsPanel and bottom-line summary helpers."""

from __future__ import annotations

from .panels.results import ResultsPanel, _breakable, _swing_table_rows, bottom_line

__all__ = ["ResultsPanel", "bottom_line", "_swing_table_rows", "_breakable"]
