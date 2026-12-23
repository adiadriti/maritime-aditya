"""Main window subpackage for the hull resistance GUI."""

from __future__ import annotations

from importlib import import_module

# The API shares a few mesh helpers with the desktop GUI. Defer CAD kernels,
# JAX and the full Qt panel tree until a caller actually uses that feature.
_EXPORTS = {
    "MainWindow": "main_window",
    "ALL_STAGES": "nav",
    "CAPTIONS": "nav",
    "PAGES": "nav",
    "Nav": "nav",
    "NavItem": "nav",
    "ProjectActionsMixin": "project_actions",
    "ROOT": "report_worker",
    "ReportWorker": "report_worker",
    "_ansys_available": "report_worker",
    "build_reports": "report_worker",
    "queue_file": "report_worker",
    "RunControllerMixin": "run_controller",
    "SceneSyncMixin": "scene_sync",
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
    "ALL_STAGES",
    "CAPTIONS",
    "MainWindow",
    "Nav",
    "NavItem",
    "PAGES",
    "ProjectActionsMixin",
    "ROOT",
    "ReportWorker",
    "RunControllerMixin",
    "SceneSyncMixin",
    "_ansys_available",
    "build_reports",
    "queue_file",
]
