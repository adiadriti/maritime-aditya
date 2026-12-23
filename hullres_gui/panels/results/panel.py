"""Results page panel: coefficients, reports, resistance curve, y+, wake, GCI, sequence, and 3-D overlays."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt, Signal

from hullres import naval_arch as na
from hullres import sanity as sanity_mod

from ... import theme
from ...state import Project
from ...widgets import (
    Card,
    ColumnFitter,
    Expander,
    KeyValueTable,
    ScrollPanel,
    button,
    caption,
    flow,
    hbox,
    hint,
    pill,
    set_pill,
    set_silent,
    spin,
    title,
)
from ..mesh import _load_json
from ..solve_monitors import _plot_widget, pg
from .summary import _breakable, _swing_table_rows, bottom_line
from .views_propulsion import ResultsViewsPropulsionMixin


class ResultsPanel(ScrollPanel, ResultsViewsPropulsionMixin):
    requestRun = Signal(list)
    requestShowYplus = Signal(object)      # path of hull_yplus.vtp (or None to clear)
    requestShowWake = Signal(object)       # path of propeller_disk_wake.vtp (or None)
    requestShowField = Signal(object, str)  # path of hull_fields.vtp + field name (CFD hull surface)
    requestShowFreeSurface = Signal(object)  # path of free_surface.vtp (or None to clear)
    requestReport = Signal()

    def __init__(self, prj: Project, parent=None):
        super().__init__(parent)
        self.prj = prj
        self.work: Optional[Path] = None
        self.add(title("Results", "Holtrop-Mennen is the baseline; the CFD coefficients, the resistance curve, y+ and the wake appear after the post stage."))
        self.add(
            hint(
                "Everything on this page is read from the work directory: resistance_results.json (single run), sweep_results.json (resistance curve), "
                "refinement_results.json (GCI). Re-run the post stage alone to refresh a result."
            )
        )
        # the run in a few sentences: what came out, how far to trust it, what to look at next
        self.bl_box = QtWidgets.QFrame()
        self.bl_box.setObjectName("callout")
        bl = QtWidgets.QVBoxLayout(self.bl_box)
        bl.setContentsMargins(14, 10, 14, 10)
        bl_cap = QtWidgets.QLabel("BOTTOM LINE")
        bl_cap.setObjectName("calloutLabel")
        self.bl_text = QtWidgets.QLabel("No post-processed run in this folder yet.")
        self.bl_text.setObjectName("calloutText")
        self.bl_text.setWordWrap(True)
        self.bl_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        bl.addWidget(bl_cap)
        bl.addWidget(self.bl_text)
        self.add(self.bl_box)

        c = Card("CFD coefficients (post stage)")
        self.table = KeyValueTable()
        self.table.setMinimumHeight(360)
        c.widget_row(self.table)
        self.cfd_lab = QtWidgets.QLabel("no CFD results yet")
        self.cfd_lab.setWordWrap(True)
        c.widget_row(self.cfd_lab)
        c.widget_row(hbox(button("Open report folder", self._open_folder), button("Reload results", self.refresh_cfd), stretch_last=True))
        self.add(c)

        rp = Card("Reports")
        self.pdf_lab = QtWidgets.QLabel("no reports yet")
        self.pdf_lab.setWordWrap(True)
        rp.widget_row(
            flow(
                button("Build reports", self.requestReport.emit, primary=True, tip="PDF, interactive HTML and PowerPoint, as ticked below"),
                button("Open PDF", self._open_pdf),
                button("Open HTML", self._open_html),
                button("Open PowerPoint", self._open_pptx, tip="The deck of the last run: conditions, key results, one picture per slide"),
                button("Report folder", self._open_report_folder),
            )
        )
        self.rep_pdf = QtWidgets.QCheckBox("PDF report (reportlab)")
        self.rep_html = QtWidgets.QCheckBox("interactive HTML report")
        self.rep_pptx = QtWidgets.QCheckBox("PowerPoint deck (python-pptx)")
        rp.widget_row(self.rep_pdf)
        rp.widget_row(self.rep_html)
        rp.widget_row(self.rep_pptx)
        rp.widget_row(self.pdf_lab)
        rp.widget_row(
            caption(
                "Both reports hold the summary, hull and conditions, the centre of gravity and stability, set-up, mesh, coefficients, the "
                "forces and moments about the CG, convergence marks, the results drawn on the geometry, the flow around the hull, wave pattern, y+, nominal wake, "
                "resistance curve, refinement study, theory and CFD side by side, set-up checks and the configuration. The HTML report adds the 3-D CFD "
                "view and hover values; it is self-contained (Plotly.js embedded) and the data behind every chart are written to "
                "report/data/ as CSV and JSON. The PowerPoint deck has a title slide, the conditions, the key results with the "
                "verdict, then one picture per slide (hydrostatics, convergence, forces, sinkage and trim, the scenes, the free "
                "surface over the wave profile, y+), the checks, and every caption in the slide notes."
            )
        )
        self.add(rp)
        # what the cover of both reports says about the document: folded, since most runs keep the defaults
        cvr = Card("Report cover")
        cvr.view_only = True
        self.cover_fields = {}
        for key, label, ghost in (
            ("title", "Title", "Still-water resistance — the project name"),
            ("client", "Client", "who the report is for"),
            ("project_number", "Project number", "job or document number"),
            ("revision", "Revision", "A, 0, Rev 2 …"),
            ("author", "Prepared by", "Adriti Techno Engineering"),
            ("checked_by", "Checked by", ""),
            ("approved_by", "Approved by", ""),
            ("date", "Date on the cover", "the day the report is built"),
        ):
            e = QtWidgets.QLineEdit()
            e.setPlaceholderText(ghost)
            e.editingFinished.connect(lambda k=key, w=e: self._set_report(k, w.text().strip() or None))
            cvr.row(label, e)
            self.cover_fields[key] = e
        self.cover_logo = QtWidgets.QLabel("none")
        self.cover_logo.setWordWrap(True)
        cvr.row("Client logo", self.cover_logo)
        cvr.widget_row(
            hbox(
                button("Choose logo…", self._choose_logo, tip="A PNG or JPEG file; it is drawn on the cover of the PDF and the HTML report"),
                button("Remove logo", lambda: (self._set_report("client_logo", None), self._refresh_cover())),
                stretch_last=True,
            )
        )
        cvr.widget_row(caption("An empty line is left out of the report. Build the reports again to see a change; the run itself is not repeated."))
        self.cover = Expander(
            "Cover details: client, project number, revision, logo",
            cvr,
            note="What the first page of both reports says about the document. Folded: the defaults are enough for a working report.",
        )
        self.add(self.cover)

        # ---- ITTC-78 full-scale extrapolation & Holtrop baseline (folded) ------------------------------
        ex = Card("Full-scale extrapolation (ITTC-78) and Holtrop baseline")
        self.it_on = QtWidgets.QCheckBox("enable ITTC-78 full-scale ship extrapolation")
        ex.widget_row(self.it_on)
        self.it_scale = spin(1.0, 500.0, 1.0, 2)
        self.it_ks = spin(0.0, 5000.0, 10.0, 1, "μm")
        self.it_1pk = spin(0.0, 3.0, 0.01, 3)
        self.it_1pk.setSpecialValueText("Holtrop (auto)")
        self.it_air_area = spin(0.0, 1e5, 1.0, 2, "m²")
        self.it_air_area.setSpecialValueText("none (0)")
        self.it_cda = spin(0.0, 3.0, 0.05, 2)
        self.hm_cstern = spin(-30.0, 30.0, 5.0, 1)
        self.hm_ca = QtWidgets.QCheckBox("include correlation allowance C_A in Holtrop baseline")
        ex.row("Scale ratio λ", self.it_scale)
        ex.row("Hull roughness k_s", self.it_ks)
        ex.row("Form factor 1+k", self.it_1pk)
        ex.row("Transverse air area", self.it_air_area)
        ex.row("Air drag coefficient C_DA", self.it_cda)
        ex.row("Holtrop stern shape C_stern", self.hm_cstern)
        ex.widget_row(self.hm_ca)
        ex.widget_row(
            caption(
                "ITTC-78 scales the model-scale CFD results to the full-scale ship (post stage); Holtrop-Mennen C_stern (-25 pram+gondola, "
                "-10 V sections, 0 normal, +10 U sections/Hogner) and C_A adjust the empirical baseline curve immediately."
            )
        )
        self.extrap_expander = Expander(
            "Full-scale extrapolation (ITTC-78) and Holtrop baseline",
            ex,
            note="Ship-scale extrapolation parameters (λ, hull roughness k_s, form factor 1+k, air drag) and Holtrop-Mennen baseline options.",
        )
        self.add(self.extrap_expander)

        self.rep_pdf.toggled.connect(lambda v: self._set_report("pdf", bool(v)))
        self.rep_html.toggled.connect(lambda v: self._set_report("html", bool(v)))
        self.rep_pptx.toggled.connect(lambda v: self._set_report("pptx", bool(v)))
        self.it_on.toggled.connect(lambda v: self._set_ittc("enabled", bool(v)))
        self.it_scale.valueChanged.connect(lambda v: self._set_ittc("scale", float(v)))
        self.it_ks.valueChanged.connect(lambda v: self._set_ittc("roughness_ks", float(v) * 1e-6))
        self.it_1pk.valueChanged.connect(lambda v: self._set_ittc("one_plus_k", float(v) if v > 0 else None))
        self.it_air_area.valueChanged.connect(lambda v: self._set_ittc("air_transverse_area_m2", float(v) if v > 0 else None))
        self.it_cda.valueChanged.connect(lambda v: self._set_ittc("air_drag_coefficient", float(v)))
        self.hm_cstern.valueChanged.connect(lambda v: self._set_holtrop("c_stern", float(v)))
        self.hm_ca.toggled.connect(lambda v: self._set_holtrop("include_correlation_allowance", bool(v)))

        sw = Card("Resistance curve — speed sweep")
        self.plot_rt = _plot_widget("Total resistance R_T", "speed [kn]", "R_T [N]")
        self.plot_ct = _plot_widget("Coefficients against Fn", "Fn", "coefficient")
        self.plot_pe = _plot_widget("Effective power P_E", "speed [kn]", "P_E [W]")
        self.v0 = spin(0.1, 100, 0.5, 1, "kn")
        self.v1 = spin(0.2, 100, 0.5, 1, "kn")
        sw.row("Holtrop range", hbox(self.v0, self.v1, button("Update", self.refresh_holtrop)))
        sw.widget_row(self.plot_rt)
        sw.widget_row(self.plot_ct)
        sw.widget_row(self.plot_pe)
        self.sweep_table = QtWidgets.QTableWidget(0, 14)
        self.sweep_table.setHorizontalHeaderLabels(
            ["V [m/s]", "kn", "Fn", "C_T", "C_F", "C_P", "R_T [N]", "Holtrop R_T [N]", "y+", "w_n", "rpm", "t", "w_T", "Verdict"]
        )
        self.sweep_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.sweep_table.verticalHeader().setVisible(False)
        self.sweep_table.setMinimumHeight(150)
        self.sweep_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        sw.widget_row(self.sweep_table)
        self.sweep_lab = QtWidgets.QLabel("no sweep yet")
        self.sweep_lab.setWordWrap(True)
        sw.widget_row(self.sweep_lab)
        self.add(sw)

        y = Card("Wall y+ on the hull")
        self.yplus_pill = pill("no data", "neutral")
        self.yplus_table = KeyValueTable()
        self.yplus_table.setMinimumHeight(200)
        y.widget_row(
            hbox(
                self.yplus_pill,
                button("Show y+ in 3-D", self._show_yplus),
                button("CAD hull", lambda: self.requestShowYplus.emit(None), ghost=True),
                stretch_last=True,
            )
        )
        self.field_combo = QtWidgets.QComboBox()
        for key, label in (
            ("cp", "pressure coefficient C_p"),
            ("pressure", "static pressure [Pa]"),
            ("wall_shear", "wall shear stress [Pa]"),
            ("vof", "water volume fraction"),
            ("yplus", "wall y+"),
        ):
            self.field_combo.addItem(label, key)
        y.row("CFD field on the hull", self.field_combo)
        y.widget_row(
            hbox(
                button("Show field in 3-D", self._show_field),        # its own row: the page fits the side panel
                button("Free surface in 3-D", self._show_free_surface, tip="CFD free surface (water fraction 0.5) coloured by elevation"),
                button("Hide", lambda: self.requestShowFreeSurface.emit(None), ghost=True),
                stretch_last=True,
            )
        )
        y.widget_row(self.yplus_table)
        self.plot_yp = _plot_widget("y+ distribution (area weighted)", "y+", "hull area [m²]", 200)
        y.widget_row(self.plot_yp)
        self.add(y)

        w = Card("Nominal wake at the propeller plane")
        self.wake_table = KeyValueTable()
        self.wake_table.setMinimumHeight(180)
        w.widget_row(hbox(button("Show wake on the disk in 3-D", self._show_wake), stretch_last=True))
        w.widget_row(self.wake_table)
        self.plot_wake = _plot_widget("Circumferential mean wake w(r)", "r / R", "1 − u/V", 200)
        w.widget_row(self.plot_wake)
        self.wake_img = QtWidgets.QLabel()
        self.wake_img.setAlignment(Qt.AlignCenter)
        self.wake_img.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        w.widget_row(self.wake_img)
        self.add(w)

        pc = Card("Propeller: self-propulsion and design data")
        self.pd_lab = QtWidgets.QLabel("No design data yet.")
        self.pd_lab.setWordWrap(True)
        self.pd_lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
        pc.row("Recommendation", self.pd_lab)
        self.pd_table = KeyValueTable()
        self.pd_table.setMinimumHeight(200)
        pc.widget_row(self.pd_table)
        self.pd_cands = QtWidgets.QTableWidget(0, 9)
        self.pd_cands.setHorizontalHeaderLabels(["Z", "A_E/A_0", "P/D", "rpm", "η_0", "η_D", "P_D", "Burrill", "Note"])
        self.pd_cands.setToolTip("One B-series candidate per blade number; the Note's tooltip gives the full reason")
        self.pd_cands.verticalHeader().setVisible(False)
        self.pd_cands.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.pd_cands.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.pd_cands.horizontalHeader().setStretchLastSection(True)
        self.pd_cands.setMinimumHeight(150)
        pc.widget_row(self.pd_cands)
        self.pd_img = QtWidgets.QLabel()
        self.pd_img.setAlignment(Qt.AlignCenter)
        self.pd_img.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        pc.widget_row(self.pd_img)
        self.pd_msg = QtWidgets.QLabel("")
        self.pd_msg.setWordWrap(True)
        pc.widget_row(
            flow(
                button(
                    "Make the design data",
                    self._make_design,
                    tip="Work out the propeller design data again from this run, with the design inputs of the Tow tank page",
                ),
                button(
                    "Use the recommended propeller",
                    self._use_design,
                    tip="Set the recommended B-series propeller and its diameter in the project, for the next self-propelled run",
                ),
                button(
                    "Recompute over whole periods",
                    self._repoint,
                    tip="The self-propulsion point again, as means over whole periods of the resistance's swing; the design "
                    "data and the reports follow (no Fluent)",
                ),
            )
        )
        pc.widget_row(self.pd_msg)
        self.add(pc)

        rf = Card("Mesh refinement study (GCI)")
        self.ref_table = QtWidgets.QTableWidget(0, 7)
        self.ref_table.setHorizontalHeaderLabels(["Level", "Factor", "Cells", "C_T", "C_F", "C_P", "R_T [N]"])
        self.ref_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.ref_table.verticalHeader().setVisible(False)
        self.ref_table.setMinimumHeight(130)
        self.ref_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        rf.widget_row(self.ref_table)
        self.gci_table = KeyValueTable()
        self.gci_table.setMinimumHeight(260)
        rf.widget_row(self.gci_table)
        self.plot_gci = _plot_widget("C_T against the relative cell size", "h / h_medium", "C_T", 200)
        rf.widget_row(self.plot_gci)
        self.add(rf)

        sq = Card("Mesh sequence")                       # the meshes of a tow-tank sequence, coarse to fine
        self.seq_table = QtWidgets.QTableWidget(0, 9)
        self.seq_table.setHorizontalHeaderLabels(
            ["Mesh", "Size factor", "Cells", "Iterations", "Wall time", "Started from", "Ended", "C_T", "Free sinkage / trim [mm / deg]"]
        )
        self.seq_table.verticalHeader().setVisible(False)
        self.seq_table.setMinimumHeight(150)
        self.seq_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        sq.widget_row(self.seq_table)
        self.seq_lab = caption("no mesh sequence in this run folder")
        sq.widget_row(self.seq_lab)
        self.seq_img = QtWidgets.QLabel()
        self.seq_img.setAlignment(Qt.AlignCenter)
        self.seq_img.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        sq.widget_row(self.seq_img)
        self.add(sq)

        th = Card("Theory and CFD side by side")          # every theoretical result beside its CFD value (hullres.theory)
        th.view_only = True
        self.th_group = QtWidgets.QComboBox()
        self.th_group.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.th_group.setMinimumContentsLength(16)
        th.row("Group", self.th_group)
        self.th_table = QtWidgets.QTableWidget(0, 5)
        self.th_table.setHorizontalHeaderLabels(["Quantity", "Theory", "CFD", "Comparison", "Method / note"])
        self.th_table.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.th_table.verticalHeader().setVisible(False)
        self.th_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.th_table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.th_table.setWordWrap(True)
        self.th_table.setTextElideMode(Qt.ElideNone)
        self.th_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.th_table.setAlternatingRowColors(True)
        self.th_table.setMinimumHeight(360)
        self._th_fit = ColumnFitter(self.th_table, max_share=0.35, wrap_rows=True)
        th.widget_row(self.th_table)
        self.th_lab = caption("no results yet")
        th.widget_row(self.th_lab)
        self.add(th)
        self._th_groups: list = []
        self.th_group.currentIndexChanged.connect(lambda _i: self._show_theory())

        wv = Card("Wave profile on the hull")
        self.plot_wave = _plot_widget("Free-surface elevation along the hull", "x / L", "z / L")
        wv.widget_row(self.plot_wave)
        self.add(wv)

        gv = Card("Results on the geometry")
        self.view_combo = QtWidgets.QComboBox()
        self.view_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.view_combo.setMinimumContentsLength(16)              # long titles must not widen the page
        gv.row("View", self.view_combo)
        gv.widget_row(hbox(button("Open image", self._open_view), button("Views folder", self._open_views_folder, ghost=True), stretch_last=True))
        self.view_img = QtWidgets.QLabel()                     # a picture label: no word wrap (it would size it as text)
        self.view_img.setAlignment(Qt.AlignCenter)
        self.view_img.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        gv.widget_row(self.view_img)
        self.view_cap = caption("no views yet: the post stage draws them (post.cfd_views)")
        gv.widget_row(self.view_cap)
        self.add(gv)
        self.view_combo.currentIndexChanged.connect(lambda _i: self._show_view())

        lc = Card("Scenes with their charts")             # a picture of the solution over the chart that goes with it
        self.layout_combo = QtWidgets.QComboBox()
        self.layout_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.layout_combo.setMinimumContentsLength(16)
        lc.row("Layout", self.layout_combo)
        lc.widget_row(hbox(button("Open both images", self._open_layout), stretch_last=True))
        self.layout_imgs, self.layout_caps = [], []
        for _k in range(2):
            img = QtWidgets.QLabel()
            img.setAlignment(Qt.AlignCenter)
            img.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
            cap = caption("")
            lc.widget_row(img)
            lc.widget_row(cap)
            self.layout_imgs.append(img)
            self.layout_caps.append(cap)
        self.layout_caps[0].setText("no layouts yet: they pair the pictures of the post stage with their charts")
        self.add(lc)
        self.layout_combo.currentIndexChanged.connect(lambda _i: self._show_layout())

        from ...flow_browser import FlowCard

        self.flow_card = FlowCard()                # the flow read back from the case and data, plane by plane
        self.add(self.flow_card)

        sm = Card("Centre of gravity, stability and moments")
        self.stab_res_table = KeyValueTable()
        self.stab_res_table.setMinimumHeight(330)
        sm.widget_row(self.stab_res_table)
        self.gz_img = QtWidgets.QLabel()
        self.gz_img.setAlignment(Qt.AlignCenter)
        self.gz_img.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        sm.widget_row(self.gz_img)
        self.add(sm)
        self.finish()
        self._range_auto = True
        self.v0.valueChanged.connect(lambda _v: setattr(self, "_range_auto", False))
        self.v1.valueChanged.connect(lambda _v: setattr(self, "_range_auto", False))
        prj.changed.connect(lambda what: self.refresh_holtrop() if what in ("waterline", "hull", "speed") else None)
        prj.changed.connect(lambda what: self._refresh_cover() if what in ("project", "config") else None)
        prj.changed.connect(lambda what: self._refresh_extrap() if what in ("project", "config", "hull", "") else None)
        self._refresh_cover()
        self._refresh_extrap()

    # -- helpers ------------------------------------------------------------------------
    def _set_ittc(self, key: str, value) -> None:
        it = self.prj.cfg.setdefault("post", {}).setdefault("ittc78_extrapolation", {})
        it[key] = value
        for w in (self.it_scale, self.it_ks, self.it_1pk, self.it_air_area, self.it_cda):
            w.setEnabled(self.it_on.isChecked())
        self.prj.touch("config")

    def _set_holtrop(self, key: str, value) -> None:
        self.prj.cfg.setdefault("holtrop", {})[key] = value
        self.prj.touch("config")
        self.refresh_holtrop()

    def _refresh_extrap(self) -> None:
        it = ((self.prj.cfg.get("post") or {}).get("ittc78_extrapolation")) or {}
        hm = self.prj.cfg.get("holtrop") or {}
        on = bool(it.get("enabled", False))
        set_silent(self.it_on, on)
        scale_default = float(self.prj.scale_ratio if self.prj.scale_ratio > 1.0 else 1.0)
        set_silent(self.it_scale, float(it.get("scale") or scale_default))
        set_silent(self.it_ks, float(it.get("roughness_ks") if it.get("roughness_ks") is not None else 150.0e-6) * 1e6)
        set_silent(self.it_1pk, float(it.get("one_plus_k") or 0.0))
        set_silent(self.it_air_area, float(it.get("air_transverse_area_m2") or 0.0))
        set_silent(self.it_cda, float(it.get("air_drag_coefficient") if it.get("air_drag_coefficient") is not None else 0.8))
        for w in (self.it_scale, self.it_ks, self.it_1pk, self.it_air_area, self.it_cda):
            w.setEnabled(on)
        set_silent(self.hm_cstern, float(hm.get("c_stern", 0.0) or 0.0))
        set_silent(self.hm_ca, bool(hm.get("include_correlation_allowance", False)))

    def set_work_dir(self, work: Path) -> None:
        self.work = Path(work)
        self.refresh_cfd()

    def _results(self) -> Optional[dict]:
        return _load_json(self.work / "post" / "resistance_results.json") if self.work else None

    def _sweep(self) -> Optional[dict]:
        return _load_json(self.work / "sweep" / "sweep_results.json") if self.work else None

    def _refine(self) -> Optional[dict]:
        return _load_json(self.work / "refine" / "refinement_results.json") if self.work else None

    def _sequence(self) -> Optional[dict]:
        return _load_json(self.work / "sequence" / "sequence_results.json") if self.work else None

    def _refresh_sequence(self) -> None:
        from hullres import scene_words

        sq = self._sequence()
        if not sq or not sq.get("levels"):
            self.seq_table.setRowCount(0)
            self.seq_lab.setText("no mesh sequence in this run folder")
            self.seq_img._full_pm = None
            self.seq_img.clear()
            return
        rows = sq["levels"]
        self.seq_table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            vals = [
                scene_words.level_label(r),
                f"{r['factor']:.3g}",
                f"{int(r['cell_count']):,}" if r.get("cell_count") else "—",
                str(r.get("iterations") or "—"),
                scene_words.wall(r.get("wall_s")),
                scene_words.started_words(r),
                str(r.get("ended") or "—"),
                "—" if r.get("C_T") is None else f"{float(r['C_T']):.5f}",
                scene_words.attitude_pair(r.get("sinkage_m"), r.get("trim_deg")),
            ]
            for j, t in enumerate(vals):
                self.seq_table.setItem(i, j, QtWidgets.QTableWidgetItem(t))
        said = scene_words.sequence_intro(sq) + (" " + scene_words.sequence_settled(sq) if scene_words.sequence_settled(sq) else "")
        self.seq_lab.setText(said)
        fig = sq.get("figure")
        pm = QtGui.QPixmap(fig) if fig and Path(fig).is_file() else None
        if pm is None or pm.isNull():
            self.seq_img._full_pm = None
            self.seq_img.clear()
        else:
            self._fit_pixmap(self.seq_img, pm)

    def _open_folder(self):
        if self.work:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self.work)))

    def _latest(self, pattern: str) -> Optional[Path]:
        if not self.work or not (self.work / "report").exists():
            return None
        files = sorted((self.work / "report").glob(pattern), key=lambda p: p.stat().st_mtime)
        return files[-1] if files else None

    def _open_pdf(self):
        p = self._latest("*.pdf")
        if p:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(p)))
        else:
            self.pdf_lab.setText("no PDF yet — build the reports first")

    def _open_html(self):
        p = self._latest("*.html")
        if p:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(p)))
        else:
            self.pdf_lab.setText("no HTML report yet — build the reports first")

    def _open_pptx(self):
        p = self._latest("*.pptx")
        if p:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(p)))
        else:
            self.pdf_lab.setText("no PowerPoint deck yet — build the reports first")

    def _open_report_folder(self):
        if self.work:
            d = self.work / "report"
            d.mkdir(parents=True, exist_ok=True)
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(d)))

    def _set_report(self, key: str, value):
        """A value of the report section: the two format switches (bool) and the cover texts (text or None)."""
        self.prj.cfg.setdefault("report", {})[key] = value
        self.prj.touch("config")

    def _show_field(self):
        r = self._results() or {}
        p = (r.get("surfaces_3d") or {}).get("hull_fields")
        if not p and self.work and (self.work / "post" / "hull_fields.vtp").exists():
            p = str(self.work / "post" / "hull_fields.vtp")
        self.requestShowField.emit(p if p and Path(p).exists() else None, str(self.field_combo.currentData()))

    def _show_free_surface(self):
        r = self._results() or {}
        p = (r.get("surfaces_3d") or {}).get("free_surface")
        if not p and self.work and (self.work / "post" / "free_surface.vtp").exists():
            p = str(self.work / "post" / "free_surface.vtp")
        self.requestShowFreeSurface.emit(p if p and Path(p).exists() else None)

    def _show_yplus(self):
        r = self._results() or {}
        p = (r.get("yplus") or {}).get("hull_surface")
        self.requestShowYplus.emit(p if p and Path(p).exists() else None)

    def _show_wake(self):
        r = self._results() or {}
        p = (r.get("nominal_wake") or {}).get("disk_surface")
        self.requestShowWake.emit(p if p and Path(p).exists() else None)

    # -- refresh ------------------------------------------------------------------------
    def refresh_holtrop(self) -> None:
        if pg is None or not self.prj.hyd:
            return
        if self._range_auto or self.v1.value() <= self.v0.value():
            vk = na.ms_to_knots(self.prj.speed_ms)
            sweep = self.prj.sweep_speeds()
            lo = min([0.3 * vk] + [na.ms_to_knots(0.8 * s) for s in sweep[:1]])
            hi = max([1.6 * vk] + [na.ms_to_knots(1.15 * s) for s in sweep[-1:]])
            set_silent(self.v0, max(0.2, lo))
            set_silent(self.v1, max(0.5, hi))
        rows = self.prj.holtrop_curve(self.v0.value(), self.v1.value())
        if rows is None:
            return
        for p in (self.plot_rt, self.plot_ct, self.plot_pe):
            p.clear()
        grey = theme.C["ink_400"]
        self.plot_rt.plot(rows[:, 0], rows[:, 1], pen=pg.mkPen(grey, width=2), name="Holtrop-Mennen")
        self.plot_pe.plot(rows[:, 0], rows[:, 2], pen=pg.mkPen(grey, width=2), name="Holtrop-Mennen")
        self.plot_ct.plot(rows[:, 4], rows[:, 3], pen=pg.mkPen(grey, width=2), name="Holtrop-Mennen C_T")
        re = na.reynolds_number(na.knots_to_ms(rows[:, 0]), self.prj.L, self.prj.rho, self.prj.mu)
        self.plot_ct.plot(rows[:, 4], 0.075 / (np.log10(re) - 2.0) ** 2, pen=pg.mkPen(grey, width=1, style=Qt.DashLine), name="ITTC-57 C_F")
        vk = na.ms_to_knots(self.prj.speed_ms)
        self.plot_rt.addItem(pg.InfiniteLine(vk, pen=pg.mkPen(theme.C["ink_400"], style=Qt.DashLine)))
        self.plot_pe.addItem(pg.InfiniteLine(vk, pen=pg.mkPen(theme.C["ink_400"], style=Qt.DashLine)))
        res = self._results()
        if res:
            fs = res.get("full_ship", {})
            self.plot_rt.plot([vk], [fs.get("R_total", float("nan"))], pen=None, symbol="o", symbolBrush=theme.C["red_700"], symbolPen=None, symbolSize=10, name="CFD design speed")
            self.plot_pe.plot([vk], [fs.get("P_E", float("nan"))], pen=None, symbol="o", symbolBrush=theme.C["red_700"], symbolPen=None, symbolSize=10)
            self.plot_ct.plot([fs.get("fn", float("nan"))], [fs.get("C_T", float("nan"))], pen=None, symbol="o", symbolBrush=theme.C["red_700"], symbolPen=None, symbolSize=10, name="CFD C_T (design)")
        sweep = self._sweep()
        if sweep and sweep.get("rows"):
            sr = sorted(sweep["rows"], key=lambda r: r["V_ms"])
            kn = [r["V_kn"] for r in sr]
            self.plot_rt.plot(kn, [r["R_T_N"] for r in sr], pen=pg.mkPen(theme.NAVY, width=2), symbol="o", symbolBrush=theme.NAVY, symbolPen=None, symbolSize=7, name="CFD sweep")
            self.plot_pe.plot(kn, [r["P_E_W"] for r in sr], pen=pg.mkPen(theme.NAVY, width=2), symbol="o", symbolBrush=theme.NAVY, symbolPen=None, symbolSize=7, name="CFD sweep")
            fns = [r["Fn"] for r in sr]
            self.plot_ct.plot(fns, [r["C_T"] for r in sr], pen=pg.mkPen(theme.NAVY, width=2), symbol="o", symbolBrush=theme.NAVY, symbolPen=None, symbolSize=7, name="CFD C_T")
            self.plot_ct.plot(fns, [r["C_F"] for r in sr], pen=pg.mkPen(theme.AMBER, width=1.5), symbol="s", symbolBrush=theme.AMBER, symbolPen=None, symbolSize=6, name="CFD C_F")
            self.plot_ct.plot(fns, [r["C_P"] for r in sr], pen=pg.mkPen(theme.C["navy_500"], width=1.5), symbol="t", symbolBrush=theme.C["navy_500"], symbolPen=None, symbolSize=6, name="CFD C_P")

    def refresh_cfd(self) -> None:
        res = self._results()
        self._refresh_single(res)
        self._refresh_bottom_line(res)
        self._refresh_sweep()
        self._refresh_refine()
        self._refresh_sequence()
        self._refresh_pdf()
        self.refresh_holtrop()
        self._refresh_views()
        self.flow_card.set_work(self.work)
        self._refresh_stability_moments(res)
        QtCore.QTimer.singleShot(0, self._refresh_theory)      # a second or two of reading: after the page is drawn


    def _fit_pixmap(self, label, pm=None) -> None:
        """Show a picture scaled to the width the page has; the full picture is kept for resizes."""
        if pm is not None:
            label._full_pm = pm
        pm = getattr(label, "_full_pm", None)
        if pm is None or pm.isNull():
            return
        w = max(240, self.viewport().width() - 72)
        label.setPixmap(pm.scaledToWidth(min(w, pm.width()), Qt.SmoothTransformation))

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        for lab in (
            getattr(self, "view_img", None),
            getattr(self, "gz_img", None),
            getattr(self, "wake_img", None),
            getattr(self, "seq_img", None),
            getattr(self, "pd_img", None),
            *getattr(self, "layout_imgs", []),
        ):
            if lab is not None and getattr(lab, "_full_pm", None) is not None:
                self._fit_pixmap(lab)

    def _choose_logo(self):
        start = str(self.prj.config_path.parent) if self.prj.config_path else str(Path.home())
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Client logo for the report cover", start, "Pictures (*.png *.jpg *.jpeg)")
        if path:
            self._set_report("client_logo", path)
            self._refresh_cover()

    def _refresh_cover(self):
        from hullres.report_cover import logo_path

        rcfg = self.prj.cfg.get("report", {}) or {}
        for key, e in self.cover_fields.items():
            if not e.hasFocus():
                e.setText("" if rcfg.get(key) is None else str(rcfg.get(key)))
        raw = rcfg.get("client_logo")
        ok = logo_path(self.prj.cfg, self.prj.base_dir)
        self.cover_logo.setText(_breakable(str(raw)) + ("" if ok else "  (not found, or not a PNG / JPEG: it will be left out)") if raw else "none")

    def _refresh_pdf(self):
        self._refresh_cover()
        self._refresh_extrap()
        rcfg = self.prj.cfg.get("report", {}) or {}
        set_silent(self.rep_pdf, bool(rcfg.get("pdf", True)))
        set_silent(self.rep_html, bool(rcfg.get("html", True)))
        set_silent(self.rep_pptx, bool(rcfg.get("pptx", True)))
        pdf, html_, deck = self._latest("*.pdf"), self._latest("*.html"), self._latest("*.pptx")
        bits = []
        if pdf:
            bits.append(f"PDF: {pdf}")
        if html_:
            bits.append(f"HTML: {html_}")
        if deck:
            bits.append(f"PowerPoint: {deck}")
        self.pdf_lab.setText(_breakable("  ·  ".join(bits)) if bits else "no reports yet")

    _refresh_reports = _refresh_pdf

    def _refresh_bottom_line(self, res: Optional[dict]) -> None:
        self.bl_text.setText(bottom_line(res) if res else "No post-processed run in this folder yet.")

    def _refresh_single(self, res: Optional[dict]):
        if not res:
            self.table.set_rows([])
            self.cfd_lab.setText("no CFD results yet" + (_breakable(f" (looked in {self.work / 'post'})") if self.work else ""))
            self.yplus_table.set_rows([])
            set_pill(self.yplus_pill, "no data", "neutral")
            self.wake_table.set_rows([])
            self._refresh_propeller(None)               # never the card of the folder shown before
            return
        fs = res.get("full_ship", {})
        fl = res.get("fluent", {})
        hm = res.get("holtrop_mennen", {})
        sym = (res.get("symmetry") or {}).get("domain", "half")
        rows = [
            ("Domain", sym),
            ("C_T (CFD)", fs.get("C_T")),
            ("C_F (CFD shear)", fs.get("C_F")),
            ("C_P (CFD pressure)", fs.get("C_P")),
            ("C_R = C_T − C_F", fs.get("C_R")),
            ("C_F ITTC-57", fs.get("C_F_ittc57")),
            ("C_W estimate", fs.get("C_W_estimate")),
            (f"(1+k) used ({(res.get('ittc78') or {}).get('one_plus_k_source') or 'Holtrop'})", fs.get("one_plus_k")),
            (
                "R_T full ship [N]"
                + (" (mean over the whole swing)" if (res.get("full_ship_last") and str(fs.get("drag_basis") or "").startswith("the mean")) else ""),
                fs.get("R_total"),
            ),
            *(
                [("R_T full ship, the last iteration [N]", (res.get("full_ship_last") or {}).get("R_total"))]
                if res.get("full_ship_last") and str(fs.get("drag_basis") or "").startswith("the mean")
                else []
            ),
            *_swing_table_rows(res),
            ("P_E [W]", fs.get("P_E")),
            ("Holtrop R_T [N]", hm.get("R_T")),
            ("Holtrop C_T", hm.get("C_T")),
            ("Fluent cd_drag", fl.get("cd_drag")),
            ("Fluent cf_friction", fl.get("cf_friction")),
            ("Vertical force [N, up +]", fs.get("F_vertical")),
            (
                (
                    (
                        "Pitch moment about the CG [N·m, bow up +]"
                        if (res.get("moments_cg") or {}).get("about_cg", True)
                        else "Pitch moment about the LCG on the waterline [N·m, bow up +]"
                    )
                    if res.get("moments_cg")
                    else "Pitch moment about midship [N·m, bow up +]"
                ),
                res["moments_cg"]["M_hydrodynamic_about_cg"][1] if res.get("moments_cg") else fs.get("M_pitch"),
            ),
            ("Sinkage est. [m, down +]", res.get("attitude_estimate", {}).get("sinkage_m") if sanity_mod.attitude_credible(res) else "not credible"),
            ("Trim est. [deg, bow down +]", res.get("attitude_estimate", {}).get("trim_deg") if sanity_mod.attitude_credible(res) else "not credible"),
            ("Cells", (res.get("mesh") or {}).get("cell_count")),
        ]
        self.table.set_rows([(k, (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else (v if v is not None else "—"))) for k, v in rows])
        self.cfd_lab.setText(_breakable(f"results: {self.work / 'post' / 'resistance_report.md'}"))
        csv = self.work / "post" / "wave_profile_hull.csv"
        if pg is not None and csv.exists():
            try:
                data = np.loadtxt(csv, delimiter=",", skiprows=1)
                self.plot_wave.clear()
                self.plot_wave.plot(data[:, 1], data[:, 3], pen=pg.mkPen(theme.NAVY, width=2))
            except Exception:
                pass
        # y+
        yp = res.get("yplus") or {}
        st = yp.get("stats") or {}
        if st and st.get("area_weighted_mean") is not None:
            tone = {"good": "good", "acceptable": "warn", "poor": "bad"}.get(yp.get("verdict", "unknown"), "neutral")
            set_pill(self.yplus_pill, yp.get("verdict", "unknown"), tone)

            def _nz(k):
                v = st.get(k)
                return float("nan") if v is None else v

            yrows = [("Area-weighted mean", st.get("area_weighted_mean")), ("Min / max", f"{_nz('min'):.3g} / {_nz('max'):.3g}")]
            if st.get("p5") is not None:
                yrows.append(("p5 / p50 / p95", f"{_nz('p5'):.1f} / {_nz('p50'):.1f} / {_nz('p95'):.1f}"))
            yrows += [("Target", st.get("target") or "—"), ("Band", f"{st['band'][0]:g} .. {st['band'][1]:g}")]
            fib = st.get("fraction_in_band")
            if fib is not None and not (isinstance(fib, float) and math.isnan(fib)):
                yrows.append(("Wetted area inside the band", f"{100 * fib:.0f} %"))
            self.yplus_table.set_rows(yrows)
            if pg is not None and st.get("histogram"):
                e = np.asarray(st["histogram"]["edges"])
                cts = np.asarray(st["histogram"]["counts"], dtype=float)
                self.plot_yp.clear()
                self.plot_yp.setLogMode(x=True, y=False)
                bg = pg.BarGraphItem(x0=np.log10(e[:-1]), x1=np.log10(e[1:]), height=cts, brush=theme.C["navy_500"], pen=pg.mkPen(theme.NAVY))
                self.plot_yp.addItem(bg)
                self.plot_yp.addItem(pg.LinearRegionItem(values=[np.log10(st["band"][0]), np.log10(st["band"][1])], movable=False, brush=pg.mkBrush(232, 161, 90, 60)))
        else:
            set_pill(self.yplus_pill, "no data", "neutral")
            self.yplus_table.set_rows([])
        # wake
        wk = res.get("nominal_wake") or {}
        if wk.get("w_nominal") is not None:
            dk = wk["disk"]
            self.wake_table.set_rows(
                [
                    ("Nominal wake fraction w_n", wk["w_nominal"]),
                    ("Mean u/V", wk["u_mean_over_V"]),
                    ("r-weighted wake", wk["w_r_weighted"]),
                    ("Local range", f"{wk['w_min']:.3f} .. {wk['w_max']:.3f}"),
                    ("Disk", f"x {dk['x']:.3g} m, z {dk['z']:.3g} m, D {dk['diameter']:.3g} m"),
                    ("Plane points", wk.get("n_points")),
                ]
            )
            if pg is not None and wk.get("radial"):
                rad = np.asarray(wk["radial"])
                self.plot_wake.clear()
                self.plot_wake.plot(rad[:, 0], rad[:, 1], pen=pg.mkPen(theme.NAVY, width=2), symbol="o", symbolBrush=theme.NAVY, symbolPen=None, symbolSize=5)
                self.plot_wake.addItem(pg.InfiniteLine(wk["w_nominal"], angle=0, pen=pg.mkPen(theme.AMBER, style=Qt.DashLine)))
            fig = wk.get("figure")
            if fig and Path(fig).exists():
                pm = QtGui.QPixmap(fig)
                if not pm.isNull():
                    self._fit_pixmap(self.wake_img, pm)
        else:
            self.wake_table.set_rows([("Nominal wake", wk.get("error", "off — enable the propeller plane on the Domain page"))])
            self.wake_img._full_pm = None
            self.wake_img.clear()
        self._refresh_propeller(res)

    def _refresh_sweep(self):
        s = self._sweep()
        if not s or not s.get("rows"):
            self.sweep_table.setRowCount(0)
            self.sweep_lab.setText("no sweep yet")
            return
        rows = sorted(s["rows"], key=lambda r: r["V_ms"])
        self.sweep_table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            vals = [
                f"{r['V_ms']:.4g}",
                f"{r['V_kn']:.3g}",
                f"{r['Fn']:.4f}",
                f"{r['C_T']:.5f}",
                f"{r['C_F']:.5f}",
                f"{r['C_P']:.5f}",
                f"{r['R_T_N']:.4g}",
                "—" if r.get("holtrop_R_T_N") is None else f"{r['holtrop_R_T_N']:.4g}",
                "—" if r.get("yplus_mean") is None else f"{r['yplus_mean']:.0f}",
                "—" if r.get("w_nominal") is None else f"{r['w_nominal']:.3f}",
                "—" if r.get("rpm") is None else f"{r['rpm']:.4g}",
                "—" if r.get("t") is None else f"{r['t']:.3f}",
                "—" if r.get("w_T") is None else f"{r['w_T']:.3f}",
                str(r.get("verdict") or "—"),
            ]
            for j, t in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(t)
                it.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                if j == len(vals) - 1 and r.get("warnings"):
                    it.setToolTip("\n".join(str(w) for w in r["warnings"]))
                elif 3 <= j <= 6 and r.get("drag_basis"):                # C_T, C_F, C_P and R_T: how they were taken
                    it.setToolTip(
                        str(r["drag_basis"])
                        + (f"; the last iteration {r['R_T_last_N']:.4g} N" if str(r["drag_basis"]).startswith("the mean") and r.get("R_T_last_N") is not None else "")
                        + (
                            f"; over {r['swing_over']}: R_T min {r['R_T_min_N']:.4g}, mean {r['R_T_mean_N']:.4g}, max {r['R_T_max_N']:.4g} N"
                            if r.get("R_T_min_N") is not None and r.get("swing_over")
                            else ""
                        )
                    )
                self.sweep_table.setItem(i, j, it)
        n_chk = sum(1 for r in rows if r.get("warnings"))
        self.sweep_lab.setText(
            _breakable(
                f"{len(rows)} speeds · mesh sized for {s.get('sizing_speed')} m/s"
                + (f" · {n_chk} with values to check (hover the verdict)" if n_chk else "")
                + f" · {self.work / 'sweep' / 'resistance_curve.png'}"
            )
        )

    def _refresh_refine(self):
        s = self._refine()
        if not s or not s.get("levels"):
            self.ref_table.setRowCount(0)
            self.gci_table.set_rows([])
            return
        from hullres import gci as gci_mod

        lv = sorted(s["levels"], key=lambda r: -r["factor"])
        self.ref_table.setRowCount(len(lv))
        for i, r in enumerate(lv):
            vals = [
                r["level"],
                f"{r['factor']:.3f}",
                f"{r['cell_count']:,}" if r.get("cell_count") else "—",
                f"{r.get('C_T', float('nan')):.5f}",
                f"{r.get('C_F', float('nan')):.5f}",
                f"{r.get('C_P', float('nan')):.5f}",
                f"{r.get('R_T_N', float('nan')):.4g}",
            ]
            for j, t in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(t)
                it.setTextAlignment(Qt.AlignCenter)
                self.ref_table.setItem(i, j, it)
        g = (s.get("gci") or {}).get("C_T")
        if g and "error" not in g:
            res = gci_mod.GCIResult(**g)
            self.gci_table.set_rows(gci_mod.summary_rows(res, "C_T"))
            if pg is not None:
                self.plot_gci.clear()
                h = [r["factor"] for r in lv]
                self.plot_gci.plot(
                    h,
                    [r.get("C_T", float("nan")) for r in lv],
                    pen=pg.mkPen(theme.NAVY, width=2),
                    symbol="o",
                    symbolBrush=theme.NAVY,
                    symbolPen=None,
                    symbolSize=7,
                    name="CFD C_T",
                )
                if res.f_ext is not None and math.isfinite(res.f_ext):
                    self.plot_gci.addItem(pg.InfiniteLine(res.f_ext, angle=0, pen=pg.mkPen(theme.C["red_700"], style=Qt.DashLine)))
        elif g:
            self.gci_table.set_rows([("GCI", g.get("error", "—"))])

    refresh_reports = _refresh_pdf
    refresh_cover = _refresh_cover
    refresh_bottom_line = _refresh_bottom_line
