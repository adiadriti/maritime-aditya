"""Backward-compatible facade re-exporting MeshPanel, SolvePanel, ResultsPanel, and shared helpers."""

from __future__ import annotations

from .panels.mesh import QUALITY, MeshPanel, _load_json, quality_of, quality_summary
from .panels.results import ResultsPanel, _breakable, _swing_table_rows, bottom_line
from .panels.solve import SolvePanel
from .panels.solve_monitors import STOP_POLICIES, _failing, _hms, _plot_widget, export_plot_data, pg, plot_series, write_series

__all__ = [
    "QUALITY",
    "quality_of",
    "quality_summary",
    "MeshPanel",
    "SolvePanel",
    "ResultsPanel",
    "STOP_POLICIES",
    "bottom_line",
    "plot_series",
    "write_series",
    "export_plot_data",
    "_plot_widget",
    "_load_json",
    "_hms",
    "_failing",
    "_swing_table_rows",
    "_breakable",
    "pg",
]
