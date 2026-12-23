"""Main window entry point and backward-compatible facade for hullres_gui."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional

import yaml

os.environ.setdefault("QT_API", "pyside6")
from qtpy import QtCore, QtWidgets  # noqa: E402

from . import theme  # noqa: E402
from .dialogs import FLUENT_STAGES, RunDialog, StartDialog, StopDialog  # noqa: E402
from .state import Project, _default_config_path, _load_default_config, _merge_defaults  # noqa: E402
from .window.nav import ALL_STAGES, CAPTIONS, PAGES, Nav, NavItem  # noqa: E402
from .window.report_worker import ReportWorker, _ansys_available, build_reports, queue_file  # noqa: E402
from .workers import PipelineWorker  # noqa: E402
from .window.main_window import MainWindow  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Hull resistance GUI (PySide6 + PyVista + PyAnsys)")
    ap.add_argument("config", nargs="?", default=None, help="project file (YAML)")
    ap.add_argument("--config", dest="config_opt", default=None, help="project file (YAML)")
    ap.add_argument("--hull", help="hull file to load at start (default: none; with a project file named here, that project's hull)")
    ap.add_argument("--demo", action="store_true", help="load the bundled Wigley demo hull at start")
    ap.add_argument("--no-hull", action="store_true", help="start empty even with a project file named here")
    ap.add_argument("--no-start-dialog", action="store_true", help="do not ask where the project should live at start-up")
    a = ap.parse_args(argv)
    raw_cfg = a.config_opt if a.config_opt is not None else a.config
    default_root_cfg = (ROOT / "config.yaml").resolve()
    default_factory_cfg = _default_config_path(ROOT).resolve()
    cfg_path = Path(raw_cfg).resolve() if raw_cfg is not None else default_root_cfg
    hull_arg = Path(a.hull).resolve() if a.hull else None
    if raw_cfg is not None and cfg_path not in (default_root_cfg, default_factory_cfg) and not cfg_path.exists():
        ap.error(f"project file not found: {cfg_path}")
    if hull_arg is not None and not hull_arg.exists():
        ap.error(f"hull file not found: {hull_arg}")
    os.chdir(ROOT)
    defaults = _load_default_config(ROOT)
    explicit_project = bool(raw_cfg is not None and cfg_path.exists() and cfg_path not in (default_root_cfg, default_factory_cfg))
    if explicit_project:
        with open(cfg_path, encoding="utf-8") as fh:
            cfg = _merge_defaults(defaults, yaml.safe_load(fh) or {})
    else:
        cfg = defaults
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setApplicationName("hullres")
    app.setOrganizationName("Adriti")
    theme.apply(app)
    prj = Project(cfg, ROOT, cfg_path if explicit_project else None)
    win = MainWindow(prj)
    win.show()
    if hull_arg is not None:
        hull = str(hull_arg)
    elif a.no_hull:
        hull = None
    elif a.demo or explicit_project:
        hull = (defaults if a.demo and not explicit_project else cfg).get("hull", {}).get("file")
    else:
        hull = None
    if hull and not Path(hull).is_absolute():
        cand = cfg_path.parent / hull
        hull = str(cand if cand.exists() else ROOT / hull)
    if hull and Path(hull).exists():
        QtCore.QTimer.singleShot(50, lambda: (win.load_hull(str(hull)), setattr(prj, "dirty", False), win._title()))
    if not explicit_project and not a.no_start_dialog and StartDialog.should_ask():
        QtCore.QTimer.singleShot(120, win.start_dialog)
    rc = app.exec()
    rw = getattr(win, "_report_worker", None)
    if rw is not None and rw.isRunning():
        rw.wait()
    prj.cleanup()
    return rc


__all__ = [
    "ROOT", "PAGES", "CAPTIONS", "ALL_STAGES", "theme", "Project", "_merge_defaults",
    "FLUENT_STAGES", "RunDialog", "StartDialog", "StopDialog", "PipelineWorker",
    "ReportWorker", "build_reports", "queue_file", "_ansys_available", "NavItem",
    "Nav", "MainWindow", "main",
]

if __name__ == "__main__":
    sys.exit(main())
