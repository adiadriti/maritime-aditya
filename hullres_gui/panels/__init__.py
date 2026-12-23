"""Modular GUI workflow panels subpackage."""

from __future__ import annotations

from importlib import import_module

# The API shares a few mesh helpers with the desktop GUI. Defer CAD kernels,
# JAX and the full Qt panel tree until a caller actually uses that feature.
_EXPORTS = {
    "BladeDesignPanel": "blade_design",
    "BoundariesPanel": "boundaries",
    "STATUS_FILL": "checks",
    "ChecksPanel": "checks",
    "EnvCheckWorker": "checks",
    "_fit_check_table": "checks",
    "_status_item": "checks",
    "DomainPanel": "domain",
    "GeometryPanel": "geometry",
    "QUALITY": "mesh",
    "MeshPanel": "mesh",
    "_load_json": "mesh",
    "quality_of": "mesh",
    "quality_summary": "mesh",
    "ResultsPanel": "results",
    "ResultsViewsPropulsionMixin": "results",
    "_breakable": "results",
    "_swing_table_rows": "results",
    "bottom_line": "results",
    "RUN_COLS": "runs",
    "RunsPanel": "runs",
    "_table": "runs",
    "SolvePanel": "solve",
    "STOP_POLICIES": "solve_monitors",
    "SolveMonitorsMixin": "solve_monitors",
    "_failing": "solve_monitors",
    "_hms": "solve_monitors",
    "_plot_widget": "solve_monitors",
    "export_plot_data": "solve_monitors",
    "pg": "solve_monitors",
    "plot_series": "solve_monitors",
    "write_series": "solve_monitors",
    "EDIT_COLS": "studies",
    "INPUT_COLS": "studies",
    "PICTURES": "studies",
    "TABLE_COLS": "studies",
    "StudiesPanel": "studies",
    "StudyReportWorker": "studies",
    "_fmt": "studies",
    "CURVE": "tow_tank",
    "SEQUENCE": "tow_tank",
    "SINGLE": "tow_tank",
    "QuickStartPanel": "tow_tank",
    "TowTankPanel": "tow_tank",
    "WaterlinePanel": "waterline",
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module = import_module("." + _EXPORTS[name], __name__)
    value = module if name == _EXPORTS[name] else getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))


__all__ = [
    "TowTankPanel",
    "QuickStartPanel",
    "SINGLE",
    "CURVE",
    "SEQUENCE",
    "GeometryPanel",
    "WaterlinePanel",
    "DomainPanel",
    "BoundariesPanel",
    "MeshPanel",
    "QUALITY",
    "quality_of",
    "quality_summary",
    "SolvePanel",
    "SolveMonitorsMixin",
    "STOP_POLICIES",
    "plot_series",
    "write_series",
    "export_plot_data",
    "ResultsPanel",
    "ResultsViewsPropulsionMixin",
    "BladeDesignPanel",
    "bottom_line",
    "StudiesPanel",
    "StudyReportWorker",
    "TABLE_COLS",
    "INPUT_COLS",
    "EDIT_COLS",
    "PICTURES",
    "RunsPanel",
    "RUN_COLS",
    "ChecksPanel",
    "EnvCheckWorker",
    "STATUS_FILL",
    "_load_json",
    "_plot_widget",
    "_hms",
    "_failing",
    "_swing_table_rows",
    "_breakable",
    "_table",
    "_status_item",
    "_fit_check_table",
    "_fmt",
    "pg",
]
