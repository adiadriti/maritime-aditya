"""Checks page: geometry/domain/mesh/solver set-up checks and background environment checks."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt, Signal

from hullres import checks as chk

from .. import doctor, theme
from ..state import Project
from ..widgets import KEEP_ALIGNMENT, Card, ScrollPanel, button, hbox, hint, pill, set_pill, title
from .runs import _table

STATUS_FILL = {"ok": theme.C["green_800"], "warn": theme.AMBER, "fail": theme.C["red_700"], "info": theme.C["navy_500"]}


def _status_item(status: str) -> QtWidgets.QTableWidgetItem:
    it = QtWidgets.QTableWidgetItem({"ok": "OK", "warn": "WARN", "fail": "FAIL", "info": "INFO"}.get(status, status.upper()))
    it.setBackground(QtGui.QColor(STATUS_FILL.get(status, theme.C["ink_500"])))
    it.setForeground(QtGui.QColor("#FFFFFF"))
    it.setFont(theme.caps_font(11))
    it.setTextAlignment(Qt.AlignCenter)
    it.setData(KEEP_ALIGNMENT, True)
    return it


def _fit_check_table(t: QtWidgets.QTableWidget, detail_col: int) -> None:
    """Fixed narrow status/area columns, a readable check column, the detail column wrapped."""
    h = t.horizontalHeader()
    widths = {0: 64, 1: 78}
    for c, w in widths.items():
        if c < detail_col:
            h.setSectionResizeMode(c, QtWidgets.QHeaderView.Fixed)
            t.setColumnWidth(c, w)
    for c in range(2, detail_col):
        h.setSectionResizeMode(c, QtWidgets.QHeaderView.Interactive)
        t.setColumnWidth(c, 170)
    h.setSectionResizeMode(detail_col, QtWidgets.QHeaderView.Stretch)
    t.resizeRowsToContents()


class EnvCheckWorker(QtCore.QThread):
    """Runs doctor.run_checks off the GUI thread so licence / disk / package probes never freeze the UI."""

    done = Signal(object, str)

    def __init__(self, renderer: str, work_dir: Path, quick: bool = False, parent=None):
        super().__init__(parent)
        self._renderer = renderer
        self._work_dir = Path(work_dir)
        self._quick = bool(quick)

    def run(self) -> None:
        try:
            rep = doctor.run_checks(renderer=self._renderer, work_dir=self._work_dir, quick=self._quick)
            self.done.emit(rep, "")
        except Exception as exc:
            self.done.emit(None, f"{type(exc).__name__}: {exc}")


class ChecksPanel(ScrollPanel):
    """Set-up checks (geometry and sizing) + environment checks (packages, Ansys)."""

    def __init__(self, prj: Project, renderer_getter, parent=None):
        super().__init__(parent)
        self.prj = prj
        self.renderer_getter = renderer_getter
        self.report: Optional[chk.Report] = None
        self.env_report: Optional[doctor.Report] = None
        self.proc: Optional[QtCore.QProcess] = None
        self._env_worker: Optional[EnvCheckWorker] = None
        self.add(title("Checks", "Geometry, domain, sizing, solver and propeller checks on the set-up — and the environment underneath."))
        self.add(hint("Check set-up runs the hydrostatics on the loaded hull and inspects every area of the case: hull orientation and watertightness, freeboard "
                      "against the bow wave, domain extents against the wavelength and depth Froude number, BOI coverage of the Kelvin wake, cells per "
                      "wavelength, hull face size, prism band, hull y+ at the sizing speed, cell budget and memory, boundary types, propeller disk, sweep "
                      "consistency. A FAIL stops nothing but tells you what would go wrong; the same checks run before every Run all."))
        s = Card("Set-up checks")
        self.pill = pill("not run", "neutral")
        s.widget_row(hbox(button("Check set-up", self.run_setup, primary=True), self.pill, stretch_last=True))
        self.table = _table(["Status", "Area", "Check", "Detail / fix"], 3, 520, wrap=True)
        s.widget_row(self.table)
        self.summary = QtWidgets.QLabel("")
        self.summary.setWordWrap(True)
        s.widget_row(self.summary)
        self.add(s)
        e = Card("Environment: packages, Ansys 2026 R1, licence, graphics")
        self.env_table = _table(["Status", "Check", "Detail / fix"], 2, 420, wrap=True)
        e.widget_row(self.env_table)
        self.run_btn = button("Run environment checks", lambda: self.run_env(background=True))
        self.fix_btn = button("Install missing", self.fix)
        self.fix_btn.setEnabled(False)
        e.widget_row(hbox(self.run_btn, self.fix_btn, stretch_last=True))
        self.out = QtWidgets.QPlainTextEdit()
        self.out.setReadOnly(True)
        self.out.setMaximumHeight(160)
        e.widget_row(self.out)
        self.add(e)
        self.finish()

    # -- set-up checks --------------------------------------------------------------------
    def run_setup(self) -> Optional[chk.Report]:
        if self.prj.full is None:
            self.summary.setText("load a hull first")
            set_pill(self.pill, "no hull", "neutral")
            return None
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            params = self.prj.compute_params()
            hull_cfd = self.prj.full.copy()                 # the checks expect the hull in the CFD frame
            hull_cfd.apply_translation(-np.asarray(self.prj.offset, dtype=float))
            self.report = chk.run_setup_checks(self.prj.to_cfg(), params, hull=hull_cfd)
        except Exception as exc:
            self.summary.setText(f"checks failed: {exc}")
            set_pill(self.pill, "error", "bad")
            return None
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self._fill(self.report)
        return self.report

    def _fill(self, rep: chk.Report) -> None:
        self.table.setRowCount(len(rep.checks))
        for i, c in enumerate(rep.checks):
            self.table.setItem(i, 0, _status_item(c.status))
            self.table.setItem(i, 1, QtWidgets.QTableWidgetItem(c.group))
            self.table.setItem(i, 2, QtWidgets.QTableWidgetItem(c.name))
            self.table.setItem(i, 3, QtWidgets.QTableWidgetItem(c.detail + (f"   →  {c.fix}" if c.fix else "")))
        _fit_check_table(self.table, 3)
        worst = rep.worst
        set_pill(self.pill, {"ok": "all clear", "warn": "warnings", "fail": "failures"}[worst], {"ok": "good", "warn": "warn", "fail": "bad"}[worst])
        self.summary.setText(rep.summary())
        self.prj.message.emit(f"set-up checks: {rep.summary()}")

    # -- environment ---------------------------------------------------------------------
    def _env_work_dir(self) -> Path:
        work = Path(self.prj.cfg.get("work_dir", "runs"))
        return work if work.is_absolute() else self.prj.base_dir / work

    def _fill_env(self, rep: doctor.Report) -> None:
        self.env_report = rep
        self.env_table.setRowCount(len(rep.checks))
        for i, ch in enumerate(rep.checks):
            self.env_table.setItem(i, 0, _status_item(ch.status))
            self.env_table.setItem(i, 1, QtWidgets.QTableWidgetItem(ch.name))
            self.env_table.setItem(i, 2, QtWidgets.QTableWidgetItem(ch.detail + (f"   →  {ch.fix}" if ch.fix else "")))
        self.env_table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Fixed)
        self.env_table.setColumnWidth(0, 64)
        self.env_table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Interactive)
        self.env_table.setColumnWidth(1, 190)
        self.env_table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        self.env_table.resizeRowsToContents()
        self.fix_btn.setEnabled(bool(doctor.fix_command(rep)))
        self.out.setPlainText(rep.text())

    def run_env(self, *, background: bool = True) -> Optional[doctor.Report]:
        renderer = str(self.renderer_getter() if self.renderer_getter else "unknown")
        work_dir = self._env_work_dir()
        if background:
            ew = getattr(self, "_env_worker", None)
            if ew is not None and ew.isRunning():
                return None
            self.run_btn.setEnabled(False)
            self.out.setPlainText("Running environment checks…")
            worker = EnvCheckWorker(renderer, work_dir, quick=False, parent=self)
            self._env_worker = worker

            def _done(rep, err):
                self.run_btn.setEnabled(True)
                if err or rep is None:
                    self.out.setPlainText(f"Environment checks failed: {err}")
                    return
                self._fill_env(rep)

            worker.done.connect(_done)
            worker.start()
            return None
        rep = doctor.run_checks(renderer=renderer, work_dir=work_dir, quick=False)
        self._fill_env(rep)
        return rep

    def stop_workers(self) -> None:
        proc = getattr(self, "proc", None)
        if proc is not None and proc.state() != QtCore.QProcess.NotRunning:
            proc.terminate()
            if not proc.waitForFinished(1500):
                proc.kill()
                proc.waitForFinished(1000)
        ew = getattr(self, "_env_worker", None)
        if ew is not None and ew.isRunning():
            ew.wait(5000)

    def fix(self) -> None:
        if self.env_report is None:
            return
        proc = getattr(self, "proc", None)
        if proc is not None and proc.state() != QtCore.QProcess.NotRunning:
            self.out.appendPlainText("an install is already running")
            return
        cmd = doctor.fix_command(self.env_report)
        if not cmd:
            return
        self.fix_btn.setEnabled(False)                     # one install at a time; it modifies the live environment
        self.out.appendPlainText("$ " + " ".join(cmd))
        self.out.appendPlainText("(this installs into the environment the GUI is running from; restart the application afterwards)")
        self.proc = QtCore.QProcess(self)
        self.proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(lambda: self.out.appendPlainText(bytes(self.proc.readAllStandardOutput()).decode(errors="replace").rstrip()))
        self.proc.finished.connect(lambda code, _s: (self.out.appendPlainText(f"[exit {code}] — restart the application to load new packages"), self.run_env(background=True)))
        self.proc.start(cmd[0], cmd[1:])
