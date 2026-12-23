"""Backward-compatible facade for SolvePanel and monitor plotting helpers."""

from __future__ import annotations

from .panels.solve import SolvePanel
from .panels.solve_monitors import STOP_POLICIES, _failing, _hms, _plot_widget, export_plot_data, pg, plot_series, write_series

__all__ = ["SolvePanel", "STOP_POLICIES", "plot_series", "write_series", "export_plot_data", "_plot_widget", "_hms", "_failing", "pg"]
