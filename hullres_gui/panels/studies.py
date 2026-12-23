"""The Studies page: several designs of the project — speeds, a table of conditions, hull files — each run on the run
queue in a folder of its own, the results side by side, a design loaded back into the pages, two designs compared.

Cards: Study (the designs of the chosen study, run it, run again what failed, load a design, export), New study (what
it varies and how each design runs), Curves (the resistance, and the sinkage and trim, against speed or design),
Compare with the base (a picture of design 1 beside the same picture of the selected design)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml
from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt, Signal

from hullres import runqueue as rq
from hullres import studies as st

from .. import theme
from ..state import Project
from ..widgets import Card, ScrollPanel, breakable, button, caption, flow, guard_plot, hbox, hint, title

try:
    import pyqtgraph as pg
except Exception:  # pragma: no cover
    pg = None

TABLE_COLS = [("n", "Design"), ("label", "Label"), ("state", "State"), ("speed", "Speed"), ("draft", "Draught [m]"), ("trim_deg", "Trim [deg]"),
              ("displacement_t", "Displacement [t]"), ("hull_file", "Hull file"), ("R_T_N", "R_T [N]"), ("C_T", "C_T"), ("P_E_W", "P_E [W]"),
              ("sinkage_mm", "Sinkage [mm]"), ("trim_free_deg", "Trim free [deg]"), ("verdict", "Verdict")]
INPUT_COLS = ("speed", "draft", "trim_deg", "displacement_t", "hull_file")
EDIT_COLS = [("label", "Label"), ("speed", "Speed"), ("draft", "Draught [m]"), ("trim_deg", "Trim [deg]"), ("displacement_t", "Displacement [t]"),
             ("hull_file", "Hull file (path)")]
# the pictures a design has, by where the post stage writes them (the views on the geometry come from views.json)
PICTURES = [("hydrostatics", "Hydrostatics", "hydro/hydrostatics.png"), ("convergence", "Convergence", "post/convergence_cd_cf.png"),
            ("attitude", "Sinkage and trim", "post/attitude_history.png"), ("forces", "Forces and moments", "post/forces_history.png"),
            ("free_surface", "Free surface and wave profile", "post/free_surface_profile.png"), ("wave_profile", "Wave profile on the hull", "post/wave_profile_hull.png"),
            ("yplus", "Wall y+ distribution", "post/yplus_histogram.png")]


def _fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.5g}"
    return str(v)


class StudyReportWorker(QtCore.QThread):
    """Builds study_report.html|pdf and study_deck.pptx off the GUI thread."""

    done = Signal(object, str)

    def __init__(self, directory: Path, study: Dict[str, Any], rows: List[Dict[str, Any]], parent=None):
        super().__init__(parent)
        self._dir = Path(directory)
        self._study = study
        self._rows = list(rows)

    def run(self) -> None:
        from hullres import study_report

        try:
            out = study_report.build(self._dir, self._study, self._rows)
            self.done.emit(out, "")
        except Exception as exc:
            self.done.emit(None, f"{type(exc).__name__}: {exc}")


class StudiesPanel(ScrollPanel):
    requestRun = Signal()            # the designs were put in the queue: start it
    requestParallel = Signal(list, int)   # the queue ids of the designs to run at once, and how many at a time
    requestLoad = Signal(str)        # YAML of a design's configuration, to load into the pages

    def __init__(self, prj: Project, parent=None):
        super().__init__(parent)
        self.prj = prj
        self.queue_getter: Optional[Callable[[], Any]] = None
        self.work_getter: Optional[Callable[[], Path]] = None
        self.cfg_getter: Optional[Callable[[], dict]] = None
        self._study: Optional[Dict[str, Any]] = None
        self._dir: Optional[Path] = None
        self._rows: List[Dict[str, Any]] = []
        self._report_worker: Optional[StudyReportWorker] = None
        self.add(title("Studies", "Several designs of this project: speeds, a table of conditions or hull files, run one after the other."))
        self.add(hint("A study starts from the project as it is now (design 1 is the base) and changes only what each design changes. "
                      "Each design runs in the run queue in a folder of its own; the table fills as they finish."))

        # ---- Study ---------------------------------------------------------------------------------------------
        c = Card("Study")
        self.pick = QtWidgets.QComboBox()
        self.pick.currentIndexChanged.connect(self._picked)
        c.row("Study", hbox(self.pick, button("Refresh", self.refresh), stretch_last=False))
        self.state_lab = QtWidgets.QLabel("No study yet: make one in 'New study' below.")
        self.state_lab.setWordWrap(True)
        c.row("Designs", self.state_lab)
        self.table = QtWidgets.QTableWidget(0, len(TABLE_COLS))
        self.table.setHorizontalHeaderLabels([h for _k, h in TABLE_COLS])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setMinimumHeight(240)
        self.table.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.table.itemSelectionChanged.connect(self._selected_changed)
        c.widget_row(self.table)
        self.at_once = QtWidgets.QSpinBox()
        self.at_once.setRange(1, 8)
        self.at_once.setValue(1)
        self.at_once.setToolTip("How many designs run at the same time; each takes a Fluent licence and a share of the cores")
        c.row("Designs at once", hbox(self.at_once, caption("1: one after the other in the run queue. More: each design takes a Fluent "
                                                            "licence, and the cores are shared out."), stretch_last=True))
        self.run_btn = button("Run the study", self._run, primary=True, tip="Put every design without a result in the run queue and start it")
        c.widget_row(flow(self.run_btn,
                          button("Run again what failed or was stopped", self._run_again, tip="Put the designs that failed or were stopped in the queue again"),
                          button("Load into the pages", self._load, tip="The selected design's configuration in the pages: its results on the Results page"),
                          button("Open folder", self._open_folder), button("Export CSV and Excel", self._export),
                          button("Study report", self._report, tip="The table, the curves and every design side by side: HTML, PDF and a deck"),
                          button("Compare in 3-D", self._compare_3d, tip="The base and the selected design in 3-D, one colour scale, linked cameras")))
        self.out_lab = QtWidgets.QLabel("")
        self.out_lab.setWordWrap(True)
        c.widget_row(self.out_lab)
        self.add(c)

        # ---- New study -----------------------------------------------------------------------------------------
        n = Card("New study")
        self.name = QtWidgets.QLineEdit()
        self.name.setPlaceholderText("e.g. speeds at design draught")
        n.row("Name", self.name)
        self.kind = QtWidgets.QComboBox()
        for k, words in st.KINDS.items():
            self.kind.addItem(words, k)
        self.kind.currentIndexChanged.connect(self._kind_changed)
        n.row("Varies", self.kind)
        self.run_kind = QtWidgets.QComboBox()
        for k, words in st.RUNS.items():
            self.run_kind.addItem(words, k)
        n.row("Each design", self.run_kind)
        self.unit = QtWidgets.QComboBox()
        self.unit.addItems(list(st.UNITS))
        n.row("Speed unit", self.unit)
        self.speeds = QtWidgets.QLineEdit()
        self.speeds.setPlaceholderText("e.g. 8, 10, 12, 14, 16")
        n.row("Speeds", self.speeds)
        self.edit = QtWidgets.QTableWidget(3, len(EDIT_COLS))
        self.edit.setHorizontalHeaderLabels([h for _k, h in EDIT_COLS])
        self.edit.verticalHeader().setVisible(False)
        self.edit.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.edit.setMinimumHeight(150)
        n.row("Conditions", self.edit)
        self.edit_btns = flow(button("Add a row", lambda: self.edit.insertRow(self.edit.rowCount())),
                              button("Remove the row", lambda: self.edit.removeRow(max(0, self.edit.currentRow())) if self.edit.rowCount() else None))
        n.widget_row(self.edit_btns)
        self.hulls = QtWidgets.QListWidget()
        self.hulls.setMinimumHeight(110)
        n.row("Hull files", self.hulls)
        self.hull_btns = flow(button("Add hull files…", self._add_hulls), button("Remove the file", self._remove_hull))
        n.widget_row(self.hull_btns)
        self.make_btn = button("Make the study", self.make, primary=True, tip="Write the study with the project as it is now as its base")
        n.widget_row(hbox(self.make_btn, stretch_last=True))
        self.make_lab = QtWidgets.QLabel("")
        self.make_lab.setWordWrap(True)
        n.widget_row(self.make_lab)
        self.add(n)

        # ---- Curves --------------------------------------------------------------------------------------------
        cv = Card("Curves")
        self.plots = []
        for t_, ylab in (("Total resistance", "R_T [N]"), ("Sinkage of the free hull (down +)", "sinkage [mm]"), ("Trim of the free hull (bow down +)", "trim [deg]")):
            if pg is not None:
                p = pg.PlotWidget()
                p.setTitle(t_, color=theme.NAVY, size="10pt", bold=True)
                p.setLabel("left", ylab, color=theme.C["ink_600"])
                p.showGrid(x=True, y=True, alpha=0.15)
                p.setMinimumHeight(190)
                p.getAxis("left").enableAutoSIPrefix(False)        # plain numbers, no "x0.001" on the axis
                guard_plot(p)
            else:
                p = QtWidgets.QLabel("pyqtgraph not installed")
            self.plots.append(p)
            cv.widget_row(p)
        self.add(cv)

        # ---- Compare -------------------------------------------------------------------------------------------
        cp = Card("Compare with the base")
        self.scene = QtWidgets.QComboBox()
        self.scene.currentIndexChanged.connect(lambda _i: self._compare())
        cp.row("Picture", self.scene)
        self.pic_a, self.pic_b = QtWidgets.QLabel(""), QtWidgets.QLabel("")
        self.cap_a, self.cap_b = QtWidgets.QLabel("Design 1 (the base)"), QtWidgets.QLabel("the selected design")
        cols = QtWidgets.QHBoxLayout()
        for pic, cap in ((self.pic_a, self.cap_a), (self.pic_b, self.cap_b)):
            v = QtWidgets.QVBoxLayout()
            pic.setAlignment(Qt.AlignLeft | Qt.AlignTop)
            pic.setMinimumHeight(120)
            pic.setCursor(Qt.PointingHandCursor)
            cap.setWordWrap(True)
            v.addWidget(cap)
            v.addWidget(pic)
            cols.addLayout(v)
        box = QtWidgets.QWidget()
        box.setLayout(cols)
        cp.widget_row(box)
        cp.widget_row(caption("Each picture keeps its own colour scale: compare the shapes, and read the values on each picture's scale. "
                              "Click a picture to open it at full size."))
        self.pic_a.mousePressEvent = lambda _e: self._open_picture(0)
        self.pic_b.mousePressEvent = lambda _e: self._open_picture(1)
        self.add(cp)
        self.finish()
        self._kind_changed()

    # ------------------------------------------------------------------ helpers
    def _queue(self):
        return self.queue_getter() if self.queue_getter else None

    def _root(self) -> Path:
        work = Path(self.work_getter() if self.work_getter else self.prj.cfg.get("work_dir", "runs/default"))
        # a design loaded into the pages: its folder lies in a study, whose studies stay the ones shown
        if (work.parent / "study.json").is_file():
            return work.parent.parent
        return st.study_root(work)

    def showEvent(self, ev) -> None:            # never change the page inside its own show event: after it
        super().showEvent(ev)
        QtCore.QTimer.singleShot(0, self.refresh)

    def _kind_changed(self, _i: int = 0) -> None:
        kind = self.kind.currentData()
        speeds = kind == "speeds"
        for w in (self.speeds,):
            w.setVisible(speeds)
            self._label_of(w).setVisible(speeds)
        for w in (self.edit, self.edit_btns):
            w.setVisible(kind == "table")
            self._label_of(w).setVisible(kind == "table")
        for w in (self.hulls, self.hull_btns):
            w.setVisible(kind == "hulls")
            self._label_of(w).setVisible(kind == "hulls")
        self.unit.setEnabled(kind != "hulls")
        # one mesh for all designs only for speeds
        i_sweep = self.run_kind.findData("sweep")
        item = self.run_kind.model().item(i_sweep)
        if item is not None:
            item.setEnabled(speeds)
        if not speeds and self.run_kind.currentData() == "sweep":
            self.run_kind.setCurrentIndex(self.run_kind.findData("single"))

    def _label_of(self, w: QtWidgets.QWidget) -> QtWidgets.QWidget:
        """The form label of a row (hidden with its field)."""
        parent = w.parentWidget()
        lay = parent.layout() if parent is not None else None
        if isinstance(lay, QtWidgets.QFormLayout):
            lab = lay.labelForField(w)
            if lab is not None:
                return lab
        return QtWidgets.QWidget()

    # ------------------------------------------------------------------ making a study
    def rows_from_inputs(self) -> List[Dict[str, Any]]:
        kind = self.kind.currentData()
        if kind == "speeds":
            txt = self.speeds.text().replace(";", ",")
            vals = [float(x) for x in txt.replace(" ", ",").split(",") if x.strip()]
            return st.speed_rows(vals)
        if kind == "hulls":
            return [{"hull_file": self.hulls.item(i).data(Qt.UserRole)} for i in range(self.hulls.count())]
        rows = []
        for r in range(self.edit.rowCount()):
            row = {}
            for j, (k, _h) in enumerate(EDIT_COLS):
                it = self.edit.item(r, j)
                row[k] = it.text().strip() if it is not None and it.text().strip() else None
            if any(row[k] for k in ("speed", "draft", "trim_deg", "displacement_t", "hull_file")):
                rows.append(row)
        return rows

    def add_hull_files(self, paths: List[str]) -> None:
        for p in paths:
            it = QtWidgets.QListWidgetItem(Path(p).name)
            it.setData(Qt.UserRole, str(p))
            it.setToolTip(str(p))
            self.hulls.addItem(it)

    def _add_hulls(self) -> None:
        paths, _f = QtWidgets.QFileDialog.getOpenFileNames(self, "Hull files of the study", str(self.prj.base_dir),
                                                           "CAD solids (*.step *.stp *.iges *.igs *.x_t *.x_b *.scdocx *.scdoc)")
        if paths:
            self.add_hull_files(paths)

    def _remove_hull(self) -> None:
        r = self.hulls.currentRow()
        if r >= 0:
            self.hulls.takeItem(r)

    def make(self) -> Optional[Path]:
        if self.prj.hull is None:
            self.make_lab.setText("Load a hull first: the study starts from the project as it is.")
            return None
        try:
            cfg = self.cfg_getter() if self.cfg_getter else self.prj.to_cfg()
            study = st.new_study(cfg, self.name.text(), self.kind.currentData(), self.run_kind.currentData(), self.rows_from_inputs(),
                                 unit=self.unit.currentText())
        except ValueError as exc:
            self.make_lab.setText(f"Not made: {exc}")
            return None
        d = self._root() / st.safe_name(study["name"])
        if (d / "study.json").exists():
            self.make_lab.setText(f"A study named {study['name']!r} is there already: give this one another name.")
            return None
        st.save(d, study)
        self.make_lab.setText(breakable(f"Made with {len(study['designs'])} designs in {d}. 'Run the study' above starts them."))
        self.refresh(select=d)
        return d

    # ------------------------------------------------------------------ the chosen study
    def refresh(self, select: Optional[Path] = None) -> None:
        dirs = st.list_studies(self._root())
        cur = select or self._dir
        self.pick.blockSignals(True)
        self.pick.clear()
        for d in dirs:
            try:
                name = st.load(d).get("name") or d.name
            except Exception:
                name = d.name
            self.pick.addItem(name, str(d))
        i = self.pick.findData(str(cur)) if cur is not None else -1
        self.pick.setCurrentIndex(i if i >= 0 else (self.pick.count() - 1))
        self.pick.blockSignals(False)
        self._picked()

    def _picked(self, _i: int = 0) -> None:
        d = self.pick.currentData()
        if not d:
            self._study, self._dir, self._rows = None, None, []
            self.state_lab.setText("No study yet: make one in 'New study' below.")
            self.table.setRowCount(0)
            self._fill_curves()
            self._fill_scenes()
            return
        self._dir = Path(d)
        try:
            self._study = st.load(self._dir)
        except Exception as exc:
            self._study, self._rows = None, []
            self.state_lab.setText(f"The study could not be read: {exc}")
            return
        self._rows = st.collect(self._dir, self._study, self._queue())
        s = self._study
        self.state_lab.setText(f"{st.KINDS[s['kind']]}, {st.RUNS[s['run']].lower()}: {st.describe(self._rows)}.")
        self._fill_table()
        self._fill_curves()
        self._fill_scenes()

    def _fill_table(self) -> None:
        used = {k for k in INPUT_COLS if any(r.get(k) is not None for r in self._rows)}
        unit = (self._study or {}).get("unit", "m/s")
        self.table.setRowCount(len(self._rows))
        for i, r in enumerate(self._rows):
            for j, (k, h) in enumerate(TABLE_COLS):
                it = QtWidgets.QTableWidgetItem(_fmt(r.get(k)))
                it.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                if k == "state" and r.get("error"):
                    it.setToolTip(str(r["error"]))
                self.table.setItem(i, j, it)
        for j, (k, h) in enumerate(TABLE_COLS):
            self.table.setColumnHidden(j, k in INPUT_COLS and k not in used)
            if k == "speed":
                self.table.horizontalHeaderItem(j).setText(f"Speed [{unit}]")
        self.table.resizeColumnsToContents()

    def _fill_curves(self) -> None:
        if pg is None:
            return
        for p in self.plots:
            p.clear()
        done = [r for r in self._rows if r.get("R_T_N") is not None]
        if not done or self._study is None:
            return
        x, xlab = st.x_axis(self._study, done)
        o = sorted(range(len(done)), key=lambda i: x[i])
        xs = [x[i] for i in o]
        for p, key, color in zip(self.plots, ("R_T_N", "sinkage_mm", "trim_free_deg"), (theme.CHART[0], theme.CHART[1 % len(theme.CHART)], theme.CHART[2 % len(theme.CHART)])):
            pts = [(x[i], done[i][key]) for i in o if done[i].get(key) is not None]
            if pts:
                p.plot([a for a, _b in pts], [b for _a, b in pts], pen=pg.mkPen(color, width=2), symbol="o", symbolBrush=color, symbolPen=None, symbolSize=8)
            p.setLabel("bottom", xlab, color=theme.C["ink_600"])
        _ = xs

    # ------------------------------------------------------------------ pictures
    def _folder_of(self, n: int) -> Optional[Path]:
        r = next((r for r in self._rows if r["n"] == n), None)
        return Path(r["folder"]) if r and r.get("folder") else None

    def _pictures(self, folder: Optional[Path]) -> Dict[str, Path]:
        out: Dict[str, Path] = {}
        if folder is None:
            return out
        for key, _t, rel in PICTURES:
            p = folder / rel
            if p.is_file():
                out[key] = p
        try:
            from hullres import cfd_views

            for key, v in cfd_views.available(folder).items():
                if v.get("png") and Path(v["png"]).is_file():
                    out[key] = Path(v["png"])
        except Exception:
            pass
        return out

    def _titles(self) -> Dict[str, str]:
        t = {k: title_ for k, title_, _r in PICTURES}
        try:
            from hullres import cfd_views

            t.update(cfd_views.TITLES)
        except Exception:
            pass
        return t

    def _fill_scenes(self) -> None:
        sel = self._selected_n()
        a, b = self._pictures(self._folder_of(1)), self._pictures(self._folder_of(sel) if sel else None)
        keys = [k for k in list(dict.fromkeys(list(a) + list(b)))]
        titles = self._titles()
        cur = self.scene.currentData()
        self.scene.blockSignals(True)
        self.scene.clear()
        for k in keys:
            self.scene.addItem(titles.get(k, k), k)
        i = self.scene.findData(cur)
        self.scene.setCurrentIndex(i if i >= 0 else (0 if keys else -1))
        self.scene.blockSignals(False)
        self._compare()

    def _selected_n(self) -> Optional[int]:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows:
            return None
        it = self.table.item(rows[0].row(), 0)
        try:
            return int(it.text()) if it is not None else None
        except ValueError:
            return None

    def _selected_changed(self) -> None:
        self._fill_scenes()

    def _compare(self) -> None:
        key = self.scene.currentData()
        sel = self._selected_n()
        self._shown = [None, None]
        for k, (lab, cap, n) in enumerate(((self.pic_a, self.cap_a, 1), (self.pic_b, self.cap_b, sel))):
            row = next((r for r in self._rows if r["n"] == n), None) if n else None
            pics = self._pictures(self._folder_of(n)) if n else {}
            p = pics.get(key) if key else None
            name = f"Design {n}: {row['label']}" if row else "Select a design in the table"
            if n == 1:
                name += " (the base)"
            cap.setText(name)
            if p is None:
                lab.setPixmap(QtGui.QPixmap())
                lab.setText("no such picture" if row else "")
                continue
            pm = QtGui.QPixmap(str(p))
            w = max(160, int((self.width() - 120) / 2))
            lab.setPixmap(pm.scaledToWidth(w, Qt.SmoothTransformation) if not pm.isNull() else QtGui.QPixmap())
            self._shown[k] = p

    def _open_picture(self, k: int) -> None:
        p = (getattr(self, "_shown", [None, None]) or [None, None])[k]
        if p is not None:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(p)))

    # ------------------------------------------------------------------ actions
    def _run(self) -> None:
        if self._study is None or self._queue() is None:
            self.out_lab.setText("Make or choose a study first.")
            return
        jobs = st.enqueue(self._dir, self._study, self._queue())
        self.out_lab.setText(f"{len(jobs)} design(s) put in the run queue." if jobs else "Every design has a result or is waiting already.")
        self._picked()
        if jobs:
            self._start(jobs)

    def _start(self, jobs) -> None:
        n = int(self.at_once.value())
        if n > 1 and len(jobs) > 1:
            self.requestParallel.emit([int(j["id"]) for j in jobs], n)
        else:
            self.requestRun.emit()

    def _run_again(self) -> None:
        if self._study is None or self._queue() is None:
            return
        again = [r["n"] for r in self._rows if r["state"] in (rq.FAILED, rq.STOPPED, st.CHANGED)]
        jobs = st.enqueue(self._dir, self._study, self._queue(), only=again, again=True) if again else []
        self.out_lab.setText(f"{len(jobs)} design(s) put in the run queue again." if jobs else "No design failed, was stopped or changed.")
        self._picked()
        if jobs:
            self._start(jobs)

    def _load(self) -> None:
        n = self._selected_n()
        if self._study is None or n is None:
            self.out_lab.setText("Select a design in the table first.")
            return
        d = next(d for d in self._study["designs"] if d["n"] == n)
        if self._study["run"] == "sweep":
            cfg = st.sweep_cfg(self._study, st.sweep_folder(self._dir))
        else:
            cfg = st.design_cfg(self._study, d, st.design_folder(self._dir, d))
        self.requestLoad.emit(yaml.safe_dump(cfg, sort_keys=False))

    def _open_folder(self) -> None:
        n = self._selected_n()
        f = self._folder_of(n) if n else self._dir
        if f is not None:
            Path(f).mkdir(parents=True, exist_ok=True)
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(f)))

    def _export(self) -> Optional[Dict[str, Optional[str]]]:
        if self._study is None:
            return None
        out = st.write_outputs(self._dir, self._study, self._rows)
        self.out_lab.setText(breakable("Written: " + ", ".join(Path(p).name for p in out.values() if p) + f" in {self._dir}"))
        return out

    def stop_workers(self) -> None:
        rw = getattr(self, "_report_worker", None)
        if rw is not None and rw.isRunning():
            rw.wait(5000)

    def build_report(
        self,
        *,
        background: Optional[bool] = None,
        on_done: Optional[Callable[[Dict[str, Optional[str]]], None]] = None,
    ) -> Optional[Dict[str, Optional[str]]]:
        """study_report.html|pdf and study_deck.pptx in the study's folder (with the table and the curves)."""
        if self._study is None:
            self.out_lab.setText("Make or choose a study first.")
            return None
        win = self.window()
        run_bg = (
            bool(background)
            if background is not None
            else bool(getattr(self, "open_files", True) and getattr(win, "interactive", False) and self.isVisible())
        )
        if run_bg:
            rw = getattr(self, "_report_worker", None)
            if rw is not None and rw.isRunning():
                self.out_lab.setText("The study report is already being built…")
                return None
            target_dir = self._dir
            worker = StudyReportWorker(target_dir, self._study, self._rows, self)
            self._report_worker = worker
            self.out_lab.setText("Building study report…")

            def _finished(out, err):
                if err:
                    self.out_lab.setText(f"Study report failed: {err}")
                    return
                if out:
                    self.out_lab.setText(breakable("Written: " + ", ".join(Path(p).name for p in out.values() if p) + f" in {target_dir}"))
                    if on_done is not None:
                        on_done(out)

            worker.done.connect(_finished)
            worker.start()
            return None
        from hullres import study_report

        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            out = study_report.build(self._dir, self._study, self._rows)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.out_lab.setText(breakable("Written: " + ", ".join(Path(p).name for p in out.values() if p) + f" in {self._dir}"))
        if on_done is not None and out:
            on_done(out)
        return out

    def _report(self) -> None:
        def _open(out: Dict[str, Optional[str]]) -> None:
            if out and out.get("html") and getattr(self, "open_files", True):
                QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(out["html"]))

        self.build_report(on_done=_open)

    def _compare_3d(self) -> None:
        n = self._selected_n()

        def _open(out: Dict[str, Optional[str]]) -> None:
            if not out or not out.get("html"):
                return
            url = QtCore.QUrl.fromLocalFile(out["html"])
            url.setFragment(f"compare-{n}" if n else "compare")
            if getattr(self, "open_files", True):
                QtGui.QDesktopServices.openUrl(url)

        self.build_report(on_done=_open)
