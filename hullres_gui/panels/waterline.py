"""Waterline set-up page: draft/displacement/trim, speed, hydrostatics and centre of gravity."""

from __future__ import annotations

from qtpy import QtWidgets
from qtpy.QtCore import Qt

from hullres import naval_arch as na

from ..state import Project
from ..widgets import Card, KeyValueTable, ScrollPanel, hbox, hint, set_silent, spin, title


class WaterlinePanel(ScrollPanel):
    def __init__(self, prj: Project, parent=None):
        super().__init__(parent)
        self.prj = prj
        self.add(title("Water baseline", "Where the water sits decides the hydrostatics, the domain and the CFD frame."))
        self.add(hint("Drag the water plane in the 3-D view, move the slider, or type a draft or displacement. The hydrostatics "
                      "below update live (NAPA HYD quantities); the CFD frame puts this waterline at z = 0."))
        c = Card("Waterline")
        self.z_spin = spin(-1e4, 1e4, 0.001, 4, "m")
        self.draft_spin = spin(0.0, 1e4, 0.001, 4, "m")
        self.disp_spin = spin(0.0, 1e7, 0.001, 4, "t")
        self.trim_spin = spin(-15.0, 15.0, 0.05, 2, "°")
        self.lpp_spin = spin(0.0, 1e4, 0.01, 4, "m")
        self.lpp_spin.setSpecialValueText("LWL (auto)")
        self.slider = QtWidgets.QSlider(Qt.Horizontal)
        self.slider.setRange(0, 1000)
        c.row("Waterline z (model)", self.z_spin)
        c.row("Draft from keel", self.draft_spin)
        c.row("Displacement", self.disp_spin)
        c.row("Static trim (bow down +)", self.trim_spin)
        c.row("Length between perpendiculars Lpp", self.lpp_spin)
        c.row("Slide", self.slider)
        self.status = QtWidgets.QLabel("")
        self.status.setObjectName("err")
        self.status.setWordWrap(True)
        c.widget_row(self.status)
        self.add(c)

        s = Card("Speed")
        self.speed_spin = spin(0.001, 1e3, 0.01, 4)
        self.speed_unit = QtWidgets.QComboBox()
        self.speed_unit.addItems(["m/s", "kn", "Fn"])
        self.at_scale = QtWidgets.QComboBox()
        self.at_scale.addItem("At model scale", "model")
        self.at_scale.addItem("At ship scale", "ship")
        s.row("Speed", hbox(self.speed_spin, self.speed_unit))
        s.row("Speed given for", self.at_scale)
        self.speed_lab = QtWidgets.QLabel("—")
        self.speed_lab.setWordWrap(True)
        s.row("Fn / Re / ITTC Cf", self.speed_lab)
        self.add(s)

        t = Card("Hydrostatics at this waterline")
        self.table = KeyValueTable()
        self.table.setMinimumHeight(520)
        t.widget_row(self.table)
        self.add(t)

        g = Card("Centre of gravity and stability")
        self.lcg_spin = spin(-1e4, 1e4, 0.001, 4, "m")
        self.lcg_auto = QtWidgets.QCheckBox("at the LCB (floats level)")
        self.kg_spin = spin(-1e4, 1e4, 0.001, 4, "m")
        self.kg_unknown = QtWidgets.QCheckBox("not known")
        self.tcg_spin = spin(-1e4, 1e4, 0.001, 4, "m")
        self.tow_spin = spin(-1e4, 1e4, 0.001, 4, "m")
        self.tow_auto = QtWidgets.QCheckBox("at the CG")
        g.row("LCG from midship (+ fwd)", hbox(self.lcg_spin, self.lcg_auto))
        g.row("KG above the keel", hbox(self.kg_spin, self.kg_unknown))
        g.row("TCG (+ starboard)", self.tcg_spin)
        g.row("Tow / thrust height above keel", hbox(self.tow_spin, self.tow_auto))
        g.widget_row(hint("GM, the trim and heel at rest and the moment centre update live. The hydro stage adds the righting-arm curve and the "
                          "hydrostatic curves; the solve takes the pitch-moment monitor about the CG; the post stage gives the moments about the CG and "
                          "the sinkage and trim of the free hull. Changing the CG needs no new mesh."))
        self.stab_table = KeyValueTable()
        self.stab_table.setMinimumHeight(290)
        g.widget_row(self.stab_table)
        self.stab_warn = QtWidgets.QLabel("")
        self.stab_warn.setObjectName("err")
        self.stab_warn.setWordWrap(True)
        g.widget_row(self.stab_warn)
        self.add(g)
        self.finish()

        self.lcg_spin.valueChanged.connect(lambda v: None if self.lcg_auto.isChecked() else self.prj.set_stability("lcg", float(v)))
        self.lcg_auto.toggled.connect(lambda on: self.prj.set_stability("lcg", None if on else float(self.lcg_spin.value())))
        self.kg_spin.valueChanged.connect(lambda v: None if self.kg_unknown.isChecked() else self.prj.set_stability("kg", float(v)))
        self.kg_unknown.toggled.connect(lambda on: self.prj.set_stability("kg", None if on else float(self.kg_spin.value())))
        self.tcg_spin.valueChanged.connect(lambda v: self.prj.set_stability("tcg", float(v)))
        self.tow_spin.valueChanged.connect(lambda v: None if self.tow_auto.isChecked() else self.prj.set_stability("tow_height", float(v)))
        self.tow_auto.toggled.connect(lambda on: self.prj.set_stability("tow_height", None if on else float(self.tow_spin.value())))

        self.z_spin.valueChanged.connect(lambda v: self.prj.set_waterline_z(v))
        self.draft_spin.valueChanged.connect(lambda v: self.prj.set_draft(v))
        self.disp_spin.valueChanged.connect(self._disp_changed)
        self.trim_spin.valueChanged.connect(lambda v: self.prj.set_trim(v))
        self.lpp_spin.valueChanged.connect(self._lpp_changed)
        self.slider.valueChanged.connect(self._slider_moved)
        self.speed_spin.valueChanged.connect(self._speed_changed)
        self.speed_unit.currentTextChanged.connect(self._speed_unit_changed)
        self.at_scale.currentIndexChanged.connect(self._at_scale_changed)
        prj.changed.connect(self.refresh)
        self.refresh("waterline")

    def _disp_changed(self, v: float):
        if not self.prj.set_displacement(v) and self.prj.hyd is not None:
            set_silent(self.disp_spin, self.prj.hyd.DISP / 1000.0)

    def _lpp_changed(self, v: float):
        lpp = float(v) if v > 0 else None
        wl = self.prj.cfg.setdefault("waterline", {})
        wl["lpp"] = lpp
        if self.prj.ap_fp is not None:
            self.prj.set_draughts_ap_fp(self.prj.ap_fp[0], self.prj.ap_fp[1], lpp)
        else:
            self.prj.touch("waterline")

    def _slider_moved(self, v: int):
        if self.prj.full is None:
            return
        z = self.prj.keel_z + (v / 1000.0) * (self.prj.top_z - self.prj.keel_z)
        self.prj.set_waterline_z(z)

    def _given_in_unit(self, unit: str) -> float:
        if unit == "Fn":
            return self.prj.froude
        v_given = self.prj.given_speed_ms
        return na.ms_to_knots(v_given) if unit == "kn" else v_given

    def _speed_changed(self, v: float):
        self.prj.set_speed(v, self.speed_unit.currentText())

    def _speed_unit_changed(self, unit: str):
        val = max(0.001, self._given_in_unit(unit))
        set_silent(self.speed_spin, val)
        self.prj.set_speed(val, unit)

    def _at_scale_changed(self, _i: int):
        self.prj.cfg.setdefault("speed", {})["at_scale"] = self.at_scale.currentData()
        self.prj.touch("speed")

    def refresh(self, what: str = ""):
        if what not in ("waterline", "hull", "speed", "config", "stability", ""):
            return
        p = self.prj
        sp_cfg = p.cfg.get("speed") or {}
        self.at_scale.blockSignals(True)
        self.at_scale.setCurrentIndex(max(0, self.at_scale.findData(str(sp_cfg.get("at_scale") or "model"))))
        self.at_scale.blockSignals(False)
        if not self.speed_unit.hasFocus():
            cfg_unit = "kn" if sp_cfg.get("speed_knots") is not None else ("Fn" if sp_cfg.get("froude") is not None else "m/s")
            set_silent(self.speed_unit, cfg_unit)
        unit = self.speed_unit.currentText()
        self.at_scale.setEnabled(p.scale_ratio > 1.0 + 1e-12 and unit != "Fn")
        wl_cfg = p.cfg.get("waterline") or {}
        set_silent(self.lpp_spin, float(wl_cfg.get("lpp") or 0.0))
        if p.full is None:
            set_silent(self.speed_spin, max(0.001, self._given_in_unit(unit)))
            self.table.set_rows([])
            self._refresh_stability()
            return
        set_silent(self.z_spin, p.z_wl)
        set_silent(self.draft_spin, p.draft)
        set_silent(self.trim_spin, p.trim_deg)
        if p.hyd:
            set_silent(self.disp_spin, p.hyd.DISP / 1000.0)
        frac = (p.z_wl - p.keel_z) / max(p.top_z - p.keel_z, 1e-12)
        set_silent(self.slider, int(round(1000 * frac)))
        set_silent(self.speed_spin, max(0.001, self._given_in_unit(unit)))
        re = p.reynolds
        from hullres import tank

        scale_txt = (
            f" · model {p.speed_ms:.4g} m/s · ship {tank.ship_speed(p.speed_ms, p.cfg):.4g} m/s"
            if p.scale_ratio > 1.0 + 1e-12
            else ""
        )
        self.speed_lab.setText(f"Fn {p.froude:.4f} · Re {re:.3e} · Cf {na.ittc57_cf(re) if re > 0 else float('nan'):.5f}{scale_txt}")
        self.status.setText(p.hyd_error if p.hyd_error else "")
        self.table.set_rows(p.hydro_summary().items())
        self._refresh_stability()

    def _refresh_stability(self):
        p = self.prj
        st = p.cfg.get("stability") or {}
        hyd = p.hyd
        lcg, kg, tow = st.get("lcg"), st.get("kg"), st.get("tow_height")
        try:
            rows, warn = p.stability_rows()
        except Exception as exc:
            rows, warn = [], [f"stability not computed: {exc}"]
        cg_now = getattr(p, "last_cg", None) or {}
        set_silent(self.lcg_auto, lcg is None)
        set_silent(
            self.lcg_spin,
            float(lcg) if lcg is not None else (float(cg_now["lcg"]) if cg_now.get("lcg") is not None else (float(hyd.LCB) if hyd else 0.0)),
        )
        self.lcg_spin.setEnabled(lcg is not None)
        set_silent(self.kg_unknown, kg is None)
        set_silent(self.kg_spin, float(kg) if kg is not None else (float(hyd.VCB) if hyd else 0.0))
        self.kg_spin.setEnabled(kg is not None)
        set_silent(self.tcg_spin, float(st.get("tcg") or 0.0))
        set_silent(self.tow_auto, tow is None)
        set_silent(self.tow_spin, float(tow) if tow is not None else (float(kg) if kg is not None else (float(hyd.T) if hyd else 0.0)))
        self.tow_spin.setEnabled(tow is not None)
        self.stab_table.set_rows(rows)
        self.stab_warn.setText("\n".join(warn))
