"""Tow tank page: a towing-tank run in four steps (Hull, Conditions, Run, Results)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Optional

from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Signal

from hullres import naval_arch as na
from hullres import tank

from ..state import Project
from ..widgets import Card, KeyValueTable, ScrollPanel, button, caption, flow, hbox, hint, ispin, set_silent, title
from .mesh import QUALITY, quality_of, quality_summary
from .tow_tank_tree import TowTankTreeMixin

SINGLE = ["hydro", "check", "geometry", "mesh", "solve", "post", "report"]
CURVE = ["hydro", "check", "geometry", "mesh", "sweep", "report"]
SEQUENCE = ["hydro", "check", "sequence", "report"]


class TowTankPanel(ScrollPanel, TowTankTreeMixin):
    requestOpenHull = Signal()
    requestRun = Signal(list)       # stages
    requestQueue = Signal(str)      # kind of queue entry: single | sweep
    requestPage = Signal(str)       # open one of the detailed pages (the expert properties)
    requestHullCheck = Signal()     # check the loaded hull (closed, manifold, the right way round)

    def __init__(self, prj: Project, parent=None):
        super().__init__(parent)
        self.prj = prj
        self.work_provider = None
        self._wl_mode = "ap_fp" if prj.ap_fp else "draft"
        self.check_result: Optional[dict] = None
        self.add(title("Tow tank", "A towing-tank run in four steps: the hull, its conditions, run, the results."))
        self.add(hint("Fill the steps from top to bottom and press Run. The domain, the refinement boxes, the boundary "
                      "types, the layers at the hull and the solver settings follow from the hull and the speed; the other "
                      "pages show what was chosen and let you change it (the expert properties). The guide in the help "
                      "panel explains every input and its links bring you back to it."))

        # ---- 1 · Hull -----------------------------------------------------------------------------------------
        h = Card("1 · Hull")
        h.widget_row(hbox(button("Open hull…", self.requestOpenHull.emit, primary=True, tip="A STEP solid (best) or a closed STL of the hull"),
                          button("Check the hull", self.requestHullCheck.emit, tip="Closed surface, edges shared by two faces, consistent normals, units"),
                          button("Geometry page", lambda: self.requestPage.emit("Geometry"), tip="Which way the hull points, which axis is up, the units"),
                          stretch_last=True))
        self.hull_lab = QtWidgets.QLabel("No hull loaded yet.")
        self.hull_lab.setWordWrap(True)
        h.row("Loaded", self.hull_lab)
        self.axes_lab = QtWidgets.QLabel("")
        self.axes_lab.setWordWrap(True)
        h.row("Axes", self.axes_lab)
        self.check_lab = QtWidgets.QLabel("Not checked yet.")
        self.check_lab.setWordWrap(True)
        h.row("Hull check", self.check_lab)
        self.add(h)

        # ---- 2 · Conditions -----------------------------------------------------------------------------------
        c = Card("2 · Conditions")
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setColumnCount(2)
        self.tree.setHeaderLabels(["Input", "Value"])
        self.tree.setRootIsDecorated(False)
        self.tree.setIndentation(14)
        self.tree.setUniformRowHeights(False)
        self.tree.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.tree.setMinimumHeight(430)
        self.tree.setProperty("tuned", True)
        self.tree.header().setStretchLastSection(True)
        self.tree.header().setSectionResizeMode(0, QtWidgets.QHeaderView.Interactive)
        self.tree.setColumnWidth(0, 190)
        c.widget_row(self.tree)
        c.widget_row(caption("Only the inputs that apply are shown. Each one is explained in the guide (the help panel, "
                             "'Tow tank'); everything else is on the detailed pages."))
        self.add(c)
        self.items: Dict[str, QtWidgets.QTreeWidgetItem] = {}
        self.editors: Dict[str, QtWidgets.QWidget] = {}
        self.prop_editors: Dict[str, QtWidgets.QWidget] = {}
        self.group_items: Dict[str, QtWidgets.QTreeWidgetItem] = {}
        self._build_tree()

        # ---- what the inputs give ---------------------------------------------------------------------------
        v = Card("What the inputs give")
        v.view_only = True
        self.values = KeyValueTable()
        self.values.setMinimumHeight(300)
        v.widget_row(self.values)
        self.fn_lab = QtWidgets.QLabel("")
        self.fn_lab.setWordWrap(True)
        self.fn_lab.setStyleSheet("color: #B42318; font-weight: 600;")
        v.widget_row(self.fn_lab)
        self.add(v)

        # ---- 3 · Run --------------------------------------------------------------------------------------------
        r = Card("3 · Run")
        self.kind_group = QtWidgets.QButtonGroup(self)
        self.kind_group.setExclusive(True)
        self.kind_res = QtWidgets.QRadioButton("Resistance only")
        self.kind_sp = QtWidgets.QRadioButton("Resistance and self-propulsion")
        self.kind_res.setToolTip("The towed hull: its resistance; the propeller disk only measures the wake there")
        self.kind_sp.setToolTip("The bare hull first (the resistance), then a working propeller disk and its self-propulsion point")
        for b in (self.kind_res, self.kind_sp):
            self.kind_group.addButton(b)
            b.toggled.connect(lambda on, _b=b: on and self._run_kind("disk" if _b is self.kind_sp else "none"))
        r.row("The run computes", hbox(self.kind_res, self.kind_sp, stretch_last=True))
        self.wake_tick = QtWidgets.QCheckBox("calculate the wake at the propeller disk")
        self.wake_tick.setToolTip("The disk measures the flow there (the nominal wake); it does not push")
        self.wake_tick.toggled.connect(lambda on: self.prj.set_propeller(enabled=bool(on)))
        r.row("Propeller disk", self.wake_tick)
        self.kind_lab = QtWidgets.QLabel("")
        self.kind_lab.setWordWrap(True)
        r.row("In this run", self.kind_lab)
        self.q_group = QtWidgets.QButtonGroup(self)
        self.q_group.setExclusive(True)
        self.q_buttons = {}
        for key in ("coarse", "medium", "fine"):
            b = button(QUALITY[key]["label"], checkable=True, tip=f"{QUALITY[key]['label']} mesh: {QUALITY[key]['say']}")
            b.setMinimumWidth(96)
            self.q_group.addButton(b)
            self.q_buttons[key] = b
            b.clicked.connect(lambda _c=False, k=key: self._set_quality(k))
        r.row("Mesh", flow(*self.q_buttons.values()))
        self.mesh_lab = QtWidgets.QLabel("")
        self.mesh_lab.setWordWrap(True)
        r.row("With this choice", self.mesh_lab)
        self.cores = ispin(1, 4096)
        self.iters = ispin(1, 200000, 100)
        r.row("Processor cores", self.cores)
        r.row("Iterations", self.iters)
        self.seq = QtWidgets.QCheckBox("solve on a sequence of meshes, coarse to fine")
        self.seq.setToolTip("Several meshes from coarse to the one chosen above, each started from the last one's solution")
        self.seq.toggled.connect(lambda v: self._sequence("enabled", bool(v)))
        r.row("Mesh sequence", self.seq)
        self.seq_free = QtWidgets.QCheckBox("move the hull to its sinkage and trim between the meshes")
        self.seq_free.setToolTip("Between two meshes the hull is set to the sinkage and trim its forces give, as a free model would float")
        self.seq_free.toggled.connect(lambda v: self._sequence("free_motion", bool(v)))
        r.row("Sinkage, trim", self.seq_free)
        self.seq_lab = QtWidgets.QLabel("")
        self.seq_lab.setWordWrap(True)
        r.row("The meshes", self.seq_lab)
        self.ready_lab = QtWidgets.QLabel("")
        self.ready_lab.setWordWrap(True)
        r.row("Ready?", self.ready_lab)
        self.run_btn = button("Run tow tank", self._run, primary=True,
                              tip="Hydrostatics, checks, domain, mesh, solve, post-processing and the reports, one after the other")
        self.queue_btn = button("Add to the queue", self._queue, tip="Put this set-up in the run queue of the Solve page instead of starting it now")
        r.widget_row(hbox(self.run_btn, self.queue_btn, stretch_last=True))
        r.widget_row(caption("The Solve page shows the progress and the two convergence checks while it runs; the inputs are "
                             "locked until it ends. A run that has not settled can be continued from the Solve page."))
        self.add(r)

        # ---- 4 · Results ----------------------------------------------------------------------------------------
        o = Card("4 · Results")
        o.view_only = True
        self.results_lab = QtWidgets.QLabel("No results yet.")
        self.results_lab.setWordWrap(True)
        o.row("Last run", self.results_lab)
        self.kpis = KeyValueTable()
        self.kpis.setMinimumHeight(220)
        o.widget_row(self.kpis)
        self.report_btn = button("Open the report", self._open_report, tip="The PDF report of the last run")
        self.deck_btn = button("Open the PowerPoint", self._open_deck, tip="The PowerPoint deck of the last run: conditions, key results, one picture per slide")
        o.widget_row(flow(button("Results page", lambda: self.requestPage.emit("Results"), primary=True,
                                 tip="Every result of the run: resistance, wave pattern, y+, wake, flow views, convergence"),
                          self.report_btn, self.deck_btn))
        self.add(o)
        self.finish()

        self.cores.valueChanged.connect(lambda v: self._solver("processor_count", int(v)))
        self.iters.valueChanged.connect(self._iterations)
        prj.changed.connect(self.refresh)
        self.refresh("")

    def _run_kind(self, model: str) -> None:
        self._prop_set("propeller.model", model)
        if model == "disk" and not bool(self.prj.propeller_cfg().get("enabled", True)):
            self.prj.set_propeller(enabled=True)

    def _solver(self, key: str, value) -> None:
        self.prj.cfg["solver"][key] = value
        self.prj.touch("config")

    def _sequence(self, key: str, value) -> None:
        self.prj.cfg.setdefault("sequence", {})[key] = value
        self.prj.touch("config")

    def _iterations(self, v: int) -> None:
        if self.curve.isChecked():
            self.prj.set_sweep(iterations_per_speed=int(v))
        else:
            self._solver("iterations", int(v))

    def _set_quality(self, key: str) -> None:
        m = self.prj.cfg["mesh"]
        m["size_factor"] = m["yplus_factor"] = float(QUALITY[key]["default"])
        m["quality"] = key
        self.prj.touch("mesh")

    def _in_unit(self, v_ms: float, unit: str) -> float:
        if unit == "kn":
            return na.ms_to_knots(v_ms)
        if unit == "Fn":
            return na.froude_number(v_ms, self.prj.L, self.prj.g) if self.prj.L > 0 else 0.0
        return v_ms

    def _unit_changed(self, unit: str) -> None:
        p = self.prj
        speeds = p.sweep_speeds() if self.curve.isChecked() else []
        v_given = p.given_speed_ms if unit != "Fn" else p.speed_ms
        p.set_speed(self._in_unit(v_given, unit), unit)
        if speeds:
            at_ship = unit != "Fn" and str((p.cfg.get("speed") or {}).get("at_scale") or "model").lower() == "ship"
            v_lo = tank.ship_speed(min(speeds), p.cfg) if at_ship else min(speeds)
            v_hi = tank.ship_speed(max(speeds), p.cfg) if at_ship else max(speeds)
            p.set_sweep(unit=unit, speeds=[], speed_min=round(self._in_unit(v_lo, unit), 4), speed_max=round(self._in_unit(v_hi, unit), 4))
        self.refresh("speed")

    def _curve_toggled(self, on: bool) -> None:
        p = self.prj
        if on:
            sw = p.sweep_cfg()
            unit = self.unit.currentText()
            v = self._in_unit(p.given_speed_ms if unit != "Fn" else p.speed_ms, unit)
            kw = {"enabled": True, "unit": unit, "speeds": [], "include_design_speed": True}
            if sw.get("unit") != unit or not sw.get("enabled"):
                kw.update(speed_min=round(0.6 * v, 4), speed_max=round(1.1 * v, 4), n_speeds=int(sw.get("n_speeds") or 5))
            p.set_sweep(**kw)
        else:
            p.set_sweep(enabled=False)

    def _curve_edit(self, **kw) -> None:
        if self.curve.isChecked():
            self.prj.set_sweep(speeds=[], **kw)

    def _sequence_on(self) -> bool:
        return self.seq.isChecked() and not self.curve.isChecked()

    def _run(self) -> None:
        self.requestRun.emit(list(CURVE if self.curve.isChecked() else (SEQUENCE if self._sequence_on() else SINGLE)))

    def _queue(self) -> None:
        self.requestQueue.emit("sweep" if self.curve.isChecked() else ("sequence" if self._sequence_on() else "single"))

    def problems(self) -> list:
        """What still stands between this page and a run, in words (empty: ready)."""
        p = self.prj
        out = []
        if p.hull is None or p.full is None:
            return ["load a hull (step 1)"]
        if p.hyd is None:
            out.append("the hull does not float at this draught: " + (p.hyd_error or "set the draught or the displacement (step 2)"))
        if p.speed_ms <= 0:
            out.append("give a speed (step 2)")
        if self.curve.isChecked() and len(p.sweep_speeds()) < 2:
            out.append("the resistance curve needs at least two different speeds (step 2)")
        try:
            p.water
        except Exception as exc:  # pragma: no cover
            out.append(f"the water: {exc}")
        return out

    def refresh(self, what: str = "") -> None:
        if what not in ("hull", "waterline", "speed", "sweep", "mesh", "config", "project", "domain", "propeller", ""):
            return
        p = self.prj
        s = p.cfg["solver"]
        sw = p.sweep_cfg()
        curve = bool(sw.get("enabled"))
        set_silent(self.cores, int(s.get("processor_count", 4)))
        set_silent(self.iters, int((sw.get("iterations_per_speed") if curve else None) or s.get("iterations", 3000)))
        key = quality_of(float(p.cfg["mesh"].get("size_factor", 1.0) or 1.0))
        for k, b in self.q_buttons.items():
            set_silent(b, k == key)
        self._refresh_tree()
        self._refresh_values()
        loaded = p.hull is not None and p.full is not None
        if not loaded:
            self.hull_lab.setText("No hull loaded yet.")
            self.axes_lab.setText("")
            self.mesh_lab.setText("")
        else:
            f = str((p.cfg.get("hull") or {}).get("file") or "")
            b = p.full.bounds
            self.hull_lab.setText(f"{Path(f).name or 'hull'} · length {b[1, 0] - b[0, 0]:.4g} m, beam {b[1, 1] - b[0, 1]:.4g} m, "
                                  f"depth {b[1, 2] - b[0, 2]:.4g} m" + (" · half hull, mirrored" if p.symmetry and p.symmetry.get("kind") == "half" else ""))
            h = p.cfg.get("hull") or {}
            self.axes_lab.setText(f"the file's {h.get('length_axis', '+x')} axis points from the stern to the bow and {h.get('up_axis', '+z')} "
                                  "is up; in the run the bow faces the inflow. Check on the Geometry page that the bow is at the right end.")
            q = quality_summary(p)
            bits = [f"<b>{QUALITY[q['quality']]['label']}</b>"]
            if q.get("cells"):
                bits.append(f"about {q['cells'] / 1e6:.2f} million cells")
            if q.get("yplus") is not None:
                bits.append(f"first cell at the hull {q['first_height'] * 1e3:.3g} mm, wall y+ about {q['yplus']:.0f}")
            self.mesh_lab.setText(" · ".join(bits))
        if what in ("hull", "project", "") and self.check_result is not None and self.check_result.get("file") != (p.cfg.get("hull") or {}).get("file"):
            self.check_result = None
        self._show_check()
        probs = self.problems()
        ncpu = os.cpu_count() or 0
        if probs:
            self.ready_lab.setText("Not yet: " + "; ".join(probs) + ".")
        else:
            n_it = int(self.iters.value()) * (len(p.sweep_speeds()) if curve else 1)
            from hullres import sequencing

            sq = sequencing.settings(p.cfg)
            seq_on = bool(sq["enabled"]) and not curve
            coarse = (sq["levels"] - 1) * int(sq["level_iterations"]) if seq_on else 0
            disk = str((p.cfg.get("propeller") or {}).get("model") or "none") == "disk"
            bare = int(((p.cfg.get("powering") or {}).get("bare_iterations")) or 1500)
            if disk:
                words = f"Yes. The bare hull at most {bare:,} iterations, then the working propeller at most {n_it:,}"
            else:
                words = f"Yes. {n_it:,} iterations" + (f" on the last mesh and at most {coarse:,} on the coarser ones" if seq_on else " in all")
            self.ready_lab.setText(words + f" on {int(self.cores.value())} of {ncpu} cores" + (f", {len(p.sweep_speeds())} speeds" if curve else "")
                                   + f". It computes {tank.run_kind_words(p.cfg)}.")
        self.run_btn.setEnabled(not probs)
        self.queue_btn.setEnabled(not probs)

    def show_check(self, result: Optional[dict]) -> None:
        self.check_result = result
        self._show_check()

    def _show_check(self) -> None:
        r = self.check_result
        if self.prj.hull is None:
            self.check_lab.setText("Load a hull first.")
        elif r is None:
            self.check_lab.setText("Not checked yet: press 'Check the hull'.")
        else:
            self.check_lab.setText(r.get("summary", ""))

    def _work(self) -> Optional[Path]:
        try:
            return Path(self.work_provider()) if self.work_provider else None
        except Exception:
            return None

    def refresh_results(self) -> None:
        work = self._work()
        res = None
        if work is not None and (work / "post" / "resistance_results.json").exists():
            try:
                res = json.loads((work / "post" / "resistance_results.json").read_text(encoding="utf-8"))
            except Exception:
                res = None
        rep = work / "report" if work is not None and (work / "report").is_dir() else None
        pdf = max(rep.glob("*.pdf"), key=lambda p: p.stat().st_mtime, default=None) if rep is not None else None
        deck = max(rep.glob("*.pptx"), key=lambda p: p.stat().st_mtime, default=None) if rep is not None else None
        self._report, self._deck = pdf, deck
        self.report_btn.setEnabled(pdf is not None)
        self.deck_btn.setEnabled(deck is not None)
        if not res:
            self.results_lab.setText("No results yet: run step 3.")
            self.kpis.set_rows([])
            return
        fs = res.get("full_ship") or {}
        sp = res.get("speed") or {}
        rows = []
        if fs.get("R_total") is not None:
            rows.append(("Total resistance R_T", f"{fs['R_total']:.4g} N (C_T {fs.get('C_T', float('nan')):.4g})"))
        if fs.get("C_F") is not None:
            rows.append(("Friction / pressure", f"C_F {fs['C_F']:.4g} · C_P {fs.get('C_P', float('nan')):.4g}"))
        if fs.get("P_E") is not None:
            rows.append(("Effective power P_E", f"{fs['P_E']:.4g} W"))
        hm = (res.get("holtrop_mennen") or {}).get("C_T")
        if hm and fs.get("C_T"):
            rows.append(("Against Holtrop-Mennen", f"{100 * (fs['C_T'] / hm - 1):+.1f} %"))
        at = res.get("attitude_estimate") or {}
        if at.get("sinkage_m") is not None:
            from hullres import sanity

            rows.append(("Sinkage (heave) / trim (pitch)", f"{at['sinkage_m'] * 1e3:.3g} mm / {at.get('trim_deg', float('nan')):.3g} deg"
                         if sanity.attitude_credible(res) else "not credible (outside the sanity limits)"))
        it78 = res.get("ittc78") or {}
        if it78.get("R_TS") is not None:
            rows.append(("Ship (ITTC-78)", f"R_T {it78['R_TS'] / 1e3:.4g} kN · P_E {it78.get('P_E_ship', float('nan')) / 1e3:.4g} kW"))
        yp = ((res.get("yplus") or {}).get("stats") or {}).get("area_weighted_mean")
        if yp is not None:
            rows.append(("Mean wall y+ on the hull", f"{yp:.3g}"))
        pw = res.get("powering") or {}
        if pw.get("rpm") is not None:
            npw = int(pw.get("n_propellers") or 1)
            rows.append(("Self-propulsion", (f"{npw} propellers · " if npw >= 2 else "") + f"{pw['rpm']:.4g} rpm · T {pw['T']:.4g} N"
                         + (" each" if npw >= 2 else "") + f" · P_D {pw['P_D']:.4g} W" + (" in total" if npw >= 2 else "")
                         + ("" if pw.get("settled") else " (not settled)")))
            sh = pw.get("ship") or {}
            if sh.get("P_DS"):
                rows.append(("Ship (ITTC-78)", f"{sh['rpm']:.4g} rpm · P_D {sh['P_DS'] / 1e3:.4g} kW · w_TS {sh['w_TS']:.3f}"))
        elif pw.get("not_computed"):
            rows.append(("Self-propulsion", "not computed: " + str(pw["not_computed"])[:120]))
        pdz = res.get("propeller_design") or {}
        rec = pdz.get("recommended") or {}
        if rec:
            rows.append(("Propeller design data", (f"{int(rec['n_propellers'])} × " if int(rec.get("n_propellers") or 1) >= 2 else "")
                         + f"B{rec['Z']}-{100 * rec['AE_A0']:.0f}, D {rec['D']:.4g} m, P/D {rec['P_D']:.3f}, "
                         f"{rec['rpm']:.4g} rpm, eta_D {rec['eta_D']:.3f}"))
        elif pdz.get("no_recommendation"):
            rows.append(("Propeller design data", str(pdz["no_recommendation"])[:140]))
        sq = res.get("sequence") or {}
        if sq:
            rows.append(("Mesh sequence", f"{sq.get('n_levels')} meshes, {sq.get('interpolated', 0)} started from the one before"
                         + ("" if sq.get("free_motion") is False else ("; sinkage and trim settled" if sq.get("settled") else
                                                                       ("; sinkage and trim NOT settled" if sq.get("settled") is False else "")))))
        from hullres import sanity, scene_words

        vm = scene_words.v_max(res)
        if vm:
            rows.append(("Fastest flow in the domain", vm.replace("fastest flow in the domain ", "")))
        v = sanity.of(res)
        rows.append(("Verdict", {"plausible": "plausible", "check": "plausible, with values to check", "invalid": "NOT VALID"}.get(v["verdict"], v["verdict"])))
        self.kpis.set_rows(rows)
        proj = res.get("project")
        name = (proj.get("name") if isinstance(proj, dict) else proj) or work.name
        self.results_lab.setText(f"{name} at {sp.get('V', float('nan')):.4g} m/s (Fn {sp.get('Fn', float('nan')):.3f}); {v['summary'][:160]}")

    def _open_report(self) -> None:
        pdf = getattr(self, "_report", None)
        if pdf is not None:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(pdf)))

    def _open_deck(self) -> None:
        deck = getattr(self, "_deck", None)
        if deck is not None:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(deck)))

    def showEvent(self, ev) -> None:
        super().showEvent(ev)
        QtCore.QTimer.singleShot(0, self.refresh_results_if_new)

    def refresh_results_if_new(self) -> None:
        work = self._work()
        f = work / "post" / "resistance_results.json" if work is not None else None
        key = (str(f), f.stat().st_mtime) if f is not None and f.exists() else (str(f), None)
        if key != getattr(self, "_results_key", ()):
            self._results_key = key
            self.refresh_results()

    _refresh_results_if_new = refresh_results_if_new


QuickStartPanel = TowTankPanel
