"""Backward-compatible facade for RunsPanel and ChecksPanel."""

from __future__ import annotations

from .panels.checks import STATUS_FILL, ChecksPanel, EnvCheckWorker, _fit_check_table, _status_item
from .panels.runs import RUN_COLS, RunsPanel, _table

__all__ = ["RunsPanel", "RUN_COLS", "ChecksPanel", "EnvCheckWorker", "STATUS_FILL", "_table", "_status_item", "_fit_check_table"]
