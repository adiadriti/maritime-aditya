"""Backward-compatible facade for StudiesPanel."""

from __future__ import annotations

from .panels.studies import EDIT_COLS, INPUT_COLS, PICTURES, TABLE_COLS, StudiesPanel, StudyReportWorker, _fmt

__all__ = ["StudiesPanel", "StudyReportWorker", "TABLE_COLS", "INPUT_COLS", "EDIT_COLS", "PICTURES", "_fmt"]
