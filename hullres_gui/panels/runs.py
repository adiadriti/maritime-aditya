"""Runs database page: browse, filter, compare, reload config, export CSV, or delete run records."""

from __future__ import annotations

from pathlib import Path
from typing import List

from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt, Signal

from hullres import rundb

from .. import theme
from ..state import Project
from ..widgets import Card, ScrollPanel, breakable, button, flow, guard_plot, hbox, hint, title

try:
    import pyqtgraph as pg
except Exception:  # pragma: no cover
    pg = None

def _table(headers: List[str], stretch_col: int, height: int = 300, wrap: bool = False) -> QtWidgets.QTableWidget:
    t = QtWidgets.QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.horizontalHeader().setSectionResizeMode(stretch_col, QtWidgets.QHeaderView.Stretch)
    t.horizontalHeader().setHighlightSections(False)
    t.verticalHeader().setVisible(False)
    t.verticalHeader().setDefaultSectionSize(30)
    t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    t.setShowGrid(False)
    t.setMinimumHeight(height)
    t.setWordWrap(wrap)
    return t


RUN_COLS = [("id", "ID"), ("created", "Created"), ("project", "Project"), ("kind", "Kind"), ("V_ms", "V [m/s]"), ("Fn", "Fn"), ("C_T", "C_T"), ("C_F", "C_F"),
            ("C_P", "C_P"), ("R_T_N", "R_T [N]"), ("cells", "Cells"), ("yplus_mean", "y+"), ("w_nominal", "w_n"),
            ("T", "T [m]"), ("trim_modelled_deg", "Trim modelled [deg]"), ("lcg", "LCG [m]"), ("kg", "KG [m]"),
            ("sinkage_free_m", "Sinkage est. [m]"), ("trim_free_deg", "Trim est. [deg]"), ("symmetry", "Domain"), ("status", "Status")]


class RunsPanel(ScrollPanel):
    requestOpenConfig = Signal(str)     # YAML text of a stored run config

    def __init__(self, prj: Project, parent=None):
        super().__init__(parent)
        self.prj = prj
        self.add(title("Runs", "Every finished run, sweep and mesh study, in one database."))
        self.add(hint("Runs are recorded in database.path (default runs/index.sqlite) when the post, sweep or refine stage finishes. Select rows to compare "
                      "their C_T against Fn, open the folder, reload the configuration into the project, or export the table."))
        c = Card("Run database")
        self.table = _table([h for _, h in RUN_COLS], 2, 320)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.table.setSortingEnabled(True)
        c.widget_row(self.table)
        self.filter = QtWidgets.QComboBox()
        self.filter.addItems(["all", "single", "sweep", "sweep-point", "refine", "refine-level"])
        c.row("Show", hbox(self.filter, button("Refresh", self.refresh), stretch_last=True))
        c.widget_row(flow(button("Open folder", self._open_folder), button("Open report", self._open_report, tip="The interactive HTML report of the selected run (the PDF when there is no HTML)"),
                          button("Load configuration", self._load_cfg, tip="Load the configuration of the selected run into the project"),
                          button("Export CSV", self._export), button("Delete", self._delete, danger=True)))
        self.db_lab = QtWidgets.QLabel("—")
        self.db_lab.setWordWrap(True)
        c.widget_row(self.db_lab)
        self.add(c)
        p = Card("Compare selected runs")
        if pg is not None:
            self.plot = pg.PlotWidget()
            self.plot.setTitle("C_T against Fn of the selected runs", color=theme.NAVY, size="11pt", bold=True)
            self.plot.setLabel("bottom", "Fn", color=theme.C["ink_600"])
            self.plot.setLabel("left", "C_T", color=theme.C["ink_600"])
            self.plot.showGrid(x=True, y=True, alpha=0.15)
            self.plot.setMinimumHeight(260)
            self.plot.addLegend(offset=(10, 10))
            guard_plot(self.plot)
        else:
            self.plot = QtWidgets.QLabel("pyqtgraph not installed")
        p.widget_row(self.plot)
        self.add(p)
        self.finish()
        self.table.itemSelectionChanged.connect(self._compare)
        self.filter.currentTextChanged.connect(lambda _v: self.refresh())
        self._rows: List[dict] = []

    def db_path(self) -> Path:
        p = Path((self.prj.cfg.get("database", {}) or {}).get("path") or "runs/index.sqlite")
        return p if p.is_absolute() else self.prj.base_dir / p

    def refresh(self):
        kind = self.filter.currentText()
        err = None
        try:
            self._rows = rundb.list_runs(self.db_path(), kind=None if kind == "all" else kind)
        except Exception as exc:
            self._rows = []
            err = f"database error: {exc}"
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(self._rows))
        for i, r in enumerate(self._rows):
            for j, (key, _h) in enumerate(RUN_COLS):
                v = r.get(key)
                if isinstance(v, float):
                    txt = f"{v:.5g}" if abs(v) < 1e5 else f"{v:.3e}"
                else:
                    txt = "" if v is None else str(v)
                it = QtWidgets.QTableWidgetItem()
                it.setData(Qt.DisplayRole, txt)
                it.setData(Qt.UserRole, r["id"])
                if j > 3:
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(i, j, it)
        self.table.setSortingEnabled(True)
        self.db_lab.setText(breakable(err or f"{len(self._rows)} run(s) in {self.db_path()}"))      # an error stays visible

    def _selected(self) -> List[dict]:
        ids = {self.table.item(idx.row(), 0).data(Qt.UserRole) for idx in self.table.selectionModel().selectedRows()}
        return [r for r in self._rows if r["id"] in ids]

    def _compare(self):
        if pg is None:
            return
        self.plot.clear()
        sel = self._selected()
        pts = [(r["Fn"], r["C_T"], r) for r in sel if r.get("Fn") is not None and r.get("C_T") is not None]
        colors = theme.CHART
        for i, (fn, ct, r) in enumerate(sorted(pts, key=lambda t: t[0])):
            self.plot.plot([fn], [ct], pen=None, symbol="o", symbolBrush=colors[i % len(colors)], symbolPen=None, symbolSize=9,
                           name=f"#{r['id']} {r.get('project', '')} {r.get('kind', '')}")

    def _open_folder(self):
        for r in self._selected()[:1]:
            if r.get("work_dir"):
                QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(r["work_dir"])))

    def _open_report(self):
        for r in self._selected()[:1]:
            cands = [r.get("report_html"), r.get("report_pdf")]
            rep = Path(str(r.get("work_dir") or "")) / "report"
            if rep.is_dir():
                cands += [str(p) for p in sorted(rep.glob("*.html"))] + [str(p) for p in sorted(rep.glob("*.pdf"))]
            for c in cands:
                if c and Path(c).is_file():
                    QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(c)))
                    return
            QtWidgets.QMessageBox.information(self, "Open report", "No report was found for this run: build the reports on the Results page.")

    def _load_cfg(self):
        for r in self._selected()[:1]:
            if r.get("config_yaml"):
                self.requestOpenConfig.emit(r["config_yaml"])

    def _export(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export runs", str(self.prj.root / "runs.csv"), "CSV (*.csv)")
        if path:
            try:
                kind = self.filter.currentText()                     # what the filter 'Show' shows, not the whole database
                rundb.export_csv(self.db_path(), path, kind=None if kind == "all" else kind)
                self.db_lab.setText(breakable(f"exported the runs shown ({kind}) to {path}"))
            except Exception as exc:
                self.db_lab.setText(breakable(f"export failed: {exc}"))

    def _delete(self):
        sel = self._selected()
        if not sel:
            return
        if QtWidgets.QMessageBox.question(self, "Delete runs", f"Remove {len(sel)} run record(s) from the database? The run folders stay on disk.") != QtWidgets.QMessageBox.Yes:
            return
        for r in sel:
            rundb.delete_run(self.db_path(), r["id"])
        self.refresh()


    refresh_if_needed = refresh
