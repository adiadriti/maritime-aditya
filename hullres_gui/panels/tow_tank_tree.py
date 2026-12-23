"""Input-tree construction, editor wiring and derived-value refresh mixin for ``TowTankPanel``."""

from __future__ import annotations

from typing import Any, Dict, Optional

from qtpy import QtCore, QtGui, QtWidgets

from hullres import naval_arch as na
from hullres import tank
from hullres import templates as tpl

from ..tank_inputs import EXTRA_INPUTS, GROUPS, SWEEP_KEYS, input_specs
from ..widgets import button, hbox, ispin, set_silent, spin


class TowTankTreeMixin:
    """Builds and refreshes the Conditions input tree and derived 'What the inputs give' table."""

    def _build_tree(self) -> None:
        specs = input_specs()
        bold = QtGui.QFont(self.tree.font())
        bold.setBold(True)
        for grp, keys in GROUPS:
            g = QtWidgets.QTreeWidgetItem([grp, ""])
            g.setFont(0, bold)
            g.setFlags(g.flags() & ~QtCore.Qt.ItemIsSelectable)
            self.tree.addTopLevelItem(g)
            self.group_items[grp] = g
            for k in keys:
                s = specs.get(k)
                if not s:
                    continue
                it = QtWidgets.QTreeWidgetItem([s["label"], ""])
                it.setToolTip(0, s.get("guide", ""))
                it.setData(0, QtCore.Qt.UserRole, k)
                g.addChild(it)
                w = self._editor(k, s)
                if w is not None:
                    w.setToolTip(s.get("guide", ""))
                    self.tree.setItemWidget(it, 1, w)
                    self.editors[k] = w
                self.items[k] = it
            g.setExpanded(True)
        self.tree.resizeColumnToContents(0)
        self.tree.setColumnWidth(0, max(170, min(self.tree.columnWidth(0) + 12, 240)))

    def _combo(self, choices) -> QtWidgets.QComboBox:
        cb = QtWidgets.QComboBox()
        for val, txt in choices:
            cb.addItem(txt, val)
        return cb

    def _editor(self, key: str, s: Dict[str, Any]) -> Optional[QtWidgets.QWidget]:
        p = self.prj
        if key == "hull.scale_ratio":
            self.scale = spin(1.0, 500.0, 1.0, 3)
            self.scale.valueChanged.connect(lambda v: p.set_scale_ratio(float(v)))
            return self.scale
        if key == "domain.symmetry":
            self.symmetry = self._combo(s["choices"])
            self.symmetry.currentIndexChanged.connect(lambda _i: p.set_symmetry(self.symmetry.currentData()))
            return self.symmetry
        if key == "fluids.water.type":
            self.water = self._combo(s["choices"])
            self.water.currentIndexChanged.connect(self._water_type)
            return self.water
        if key == "fluids.water.temperature_c":
            self.temperature = spin(0.1, 50.0, 0.5, 1, " °C")
            self.temperature.valueChanged.connect(lambda v: p.set_water(temperature_c=float(v)))
            return self.temperature
        if key == "fluids.water.density":
            self.density = spin(500.0, 2000.0, 0.1, 4, " kg/m³")
            self.density.valueChanged.connect(lambda v: p.set_water(density=float(v)))
            return self.density
        if key == "fluids.water.viscosity":
            self.viscosity = spin(1e-5, 0.1, 1e-5, 7, " Pa s")
            self.viscosity.valueChanged.connect(lambda v: p.set_water(viscosity=float(v)))
            return self.viscosity
        if key == "waterline.mode":
            self.wl_mode = self._combo(s["choices"])
            self.wl_mode.currentIndexChanged.connect(self._wl_mode_changed)
            return self.wl_mode
        if key == "waterline.draft":
            self.draft = spin(0.0, 1e4, 0.001, 4, " m")
            self.draft.valueChanged.connect(lambda v: p.set_draft(float(v)))
            return self.draft
        if key == "waterline.trim_deg":
            self.trim = spin(-10.0, 10.0, 0.05, 3, " deg")
            self.trim.valueChanged.connect(lambda v: p.set_trim(float(v)))
            return self.trim
        if key == "waterline.draft_ap":
            self.draft_ap = spin(0.0, 1e4, 0.001, 4, " m")
            self.draft_ap.valueChanged.connect(lambda _v: self._ap_fp())
            return self.draft_ap
        if key == "waterline.draft_fp":
            self.draft_fp = spin(0.0, 1e4, 0.001, 4, " m")
            self.draft_fp.valueChanged.connect(lambda _v: self._ap_fp())
            return self.draft_fp
        if key == "waterline.displacement_t":
            self.disp = spin(0.0, 1e9, 0.001, 4, " t")
            self.disp.valueChanged.connect(self._disp_changed)
            return self.disp
        if key == "speed":
            self.speed = spin(0.001, 1e3, 0.01, 4)
            self.unit = QtWidgets.QComboBox()
            self.unit.addItems(["m/s", "kn", "Fn"])
            self.speed.valueChanged.connect(lambda v: p.set_speed(float(v), self.unit.currentText()))
            self.unit.currentTextChanged.connect(self._unit_changed)
            self.speed_lab = QtWidgets.QLabel("")
            self.speed_lab.setWordWrap(True)
            box = QtWidgets.QWidget()
            lay = QtWidgets.QVBoxLayout(box)
            lay.setContentsMargins(0, 2, 0, 2)
            lay.setSpacing(2)
            lay.addWidget(hbox(self.speed, self.unit, stretch_last=True))
            lay.addWidget(self.speed_lab)
            return box
        if key == "speed.at_scale":
            self.at_scale = self._combo([["model", "the model"], ["ship", "the ship"]])
            self.at_scale.currentIndexChanged.connect(self._at_scale)
            return self.at_scale
        if key == "sweep.enabled":
            self.curve = QtWidgets.QCheckBox("compute a resistance curve")
            self.curve.toggled.connect(self._curve_toggled)
            return self.curve
        if key == "sweep.speed_min":
            self.c_min = spin(0.001, 1e4, 0.05, 4)
            self.c_min.valueChanged.connect(lambda v: self._curve_edit(speed_min=float(v)))
            return self.c_min
        if key == "sweep.speed_max":
            self.c_max = spin(0.001, 1e4, 0.05, 4)
            self.c_max.valueChanged.connect(lambda v: self._curve_edit(speed_max=float(v)))
            return self.c_max
        if key == "sweep.n_speeds":
            self.c_n = ispin(2, 40)
            self.c_n.valueChanged.connect(lambda v: self._curve_edit(n_speeds=int(v)))
            return self.c_n
        if key in (
            "propeller.model", "propeller.hand", "propeller.open_water.source", "propeller.placement",
            "propeller_design.wake_source", "propeller_design.cavitation_line", "propeller.arrangement", "propeller.twin_hand",
            "powering.propeller_update", "propeller_design.diameter_rule",
        ):
            choices = list(s["choices"])
            if key == "propeller.placement" and not any(c[0] == "absolute" for c in choices):
                choices.append(["absolute", "custom coordinates (Domain page)"])
            if key == "powering.propeller_update" and not any(c[0] == "synthesized_blade" for c in choices):
                choices.append(["synthesized_blade", "synthesized 3D blade (from Blade design)"])
            if key == "propeller.open_water.source" and not any(c[0] == "synthesized_blade" for c in choices):
                choices.append(["synthesized_blade", "synthesized 3D blade (BEM / lifting-line)"])
            cb = self._combo(choices)
            cb.currentIndexChanged.connect(lambda _i, k=key, w=cb: self._prop_set(k, w.currentData()))
            self.prop_editors[key] = cb
            return cb
        if key == "propeller.open_water.file":
            ed = QtWidgets.QLineEdit()
            ed.setPlaceholderText("a CSV with J, KT, KQ")
            ed.editingFinished.connect(lambda: self._prop_set(key, ed.text().strip() or None))
            pick = button("Choose curve…", lambda: self._pick_curve(ed), tip="Choose the CSV file of the open-water curve")
            self.prop_editors[key] = ed
            return hbox(ed, pick, stretch_last=False)
        if key == "powering.max_passes":
            w = ispin(2, 3)
            w.valueChanged.connect(lambda v: self._prop_set(key, int(v)))
            self.prop_editors[key] = w
            return w
        if key == "propeller.open_water.Z":
            w = ispin(2, 7)
            w.valueChanged.connect(lambda v: self._prop_set(key, int(v)))
            self.prop_editors[key] = w
            return w
        if key in (
            "propeller.open_water.AE_A0", "propeller.open_water.P_D", "propeller.open_water.chord_07_over_D",
            "propeller.open_water.thickness_07_over_c", "propeller.open_water.test_reynolds", "propeller.diameter_over_T",
            "propeller.z_over_T", "propeller.x_over_L_from_fp", "propeller.hub_ratio", "propeller.tip_clearance_over_D", "propeller.y_over_B",
            "propeller_design.max_diameter_over_T", "propeller_design.shaft_rpm", "propeller_design.shaft_efficiency",
            "propeller_design.sea_margin", "propeller_design.engine_margin", "propeller_design.diameter_tolerance",
        ):
            w = spin(float(s["min"]), float(s["max"]), float(s["step"]), int(s["decimals"]))
            w.valueChanged.connect(lambda v, k=key: self._prop_set(k, float(v)))
            self.prop_editors[key] = w
            return w
        return None

    def _pick_curve(self, ed: QtWidgets.QLineEdit) -> None:
        path, _f = QtWidgets.QFileDialog.getOpenFileName(self, "Open-water curve", str(self.prj.base_dir), "CSV (*.csv *.txt)")
        if path:
            ed.setText(path)
            self._prop_set("propeller.open_water.file", path)

    @staticmethod
    def _format_synthesized_summary(summ: Dict[str, Any]) -> str:
        parts = []
        if summ.get("Z") is not None:
            parts.append(f"Z = {int(summ['Z'])}")
        d_val = summ.get("D_m")
        if d_val is None:
            d_val = summ.get("D") if summ.get("D") is not None else summ.get("diameter")
        if d_val is not None:
            parts.append(f"D = {float(d_val):.3f} m")
        if summ.get("AE_A0") is not None:
            parts.append(f"AE/A0 = {float(summ['AE_A0']):.3f}")
        pd_val = summ.get("P_D_07") if summ.get("P_D_07") is not None else summ.get("P_D")
        if pd_val is not None:
            parts.append(f"P/D(0.7R) = {float(pd_val):.3f}")
        eta_val = summ.get("eta_0") if summ.get("eta_0") is not None else summ.get("eta0")
        if eta_val is not None:
            parts.append(f"η_0 = {float(eta_val):.3f}")
        return ", ".join(parts)

    def _prop_set(self, key: str, value) -> None:
        """A propulsion input: written into the project (a working disk makes the automatic domain full)."""
        if key == "propeller.placement" and value in ("auto", "ratios"):
            pc = self.prj.propeller_cfg()
            for k in ("x", "z", "diameter", "hub_diameter"):
                pc[k] = None
        tpl.set_key(self.prj.cfg, key, value)
        if key == "powering.propeller_update" and value == "synthesized_blade":
            tpl.set_key(self.prj.cfg, "propeller.open_water.source", "synthesized_blade")
        elif key == "propeller.open_water.source" and value == "synthesized_blade":
            tpl.set_key(self.prj.cfg, "propeller.open_water.source", "synthesized_blade")
            tpl.set_key(self.prj.cfg, "powering.propeller_update", "synthesized_blade")
        self.prj.touch("propeller")

    def _disp_changed(self, v: float) -> None:
        self.prj.cfg.setdefault("waterline", {})["mode"] = "displacement"
        if not self.prj.set_displacement(float(v)) and self.prj.hyd is not None:
            set_silent(self.disp, self.prj.hyd.DISP / 1000.0)

    def _water_type(self, _i: int) -> None:
        wt = self.water.currentData()
        kw = {"type": wt}
        if wt in tank.TABLES and self.prj.cfg["fluids"]["water"].get("temperature_c") is None:
            kw["temperature_c"] = 15.0
        self.prj.set_water(**kw)

    def _wl_mode_changed(self, _i: int) -> None:
        mode = self.wl_mode.currentData()
        self._wl_mode = mode
        p = self.prj
        wl = p.cfg.setdefault("waterline", {})
        wl["mode"] = mode
        if mode == "ap_fp" and p.hyd is not None and p.ap_fp is None:
            T = float(p.draft)
            p.set_draughts_ap_fp(T, T)
        elif mode == "displacement":
            p._leave_ap_fp()
            wl["mode"] = "displacement"
            if p.hyd is not None:
                wl["displacement_t"] = round(float(p.hyd.DISP / 1000.0), 6)
            p.touch("waterline")
        elif mode == "draft":
            wl["displacement_t"] = None
            if p.ap_fp is not None:
                p.set_draft(float(p.draft))
            else:
                p.touch("waterline")
        self.refresh("waterline")

    def _ap_fp(self) -> None:
        self._wl_mode = "ap_fp"
        self.prj.set_draughts_ap_fp(float(self.draft_ap.value()), float(self.draft_fp.value()), (self.prj.ap_fp or (0, 0, None))[2])

    def _at_scale(self, _i: int) -> None:
        self.prj.cfg.setdefault("speed", {})["at_scale"] = self.at_scale.currentData()
        self.prj.touch("speed")

    def focus_input(self, key: str) -> bool:
        """Select an input in the tree, scroll to it, put the cursor in its field and mark it for a moment."""
        it = self.items.get(key)
        if it is None:
            return False
        if it.isHidden():
            it = it.parent() or it
        self.tree.setCurrentItem(it)
        self.tree.scrollToItem(it)
        try:
            self.ensureWidgetVisible(self.tree, 40, 120)
        except Exception:
            pass
        w = self.editors.get(key)
        if w is not None and not self.items[key].isHidden():
            target = w if w.focusPolicy() != QtCore.Qt.NoFocus else (w.findChild(QtWidgets.QAbstractSpinBox) or w)
            target.setFocus(QtCore.Qt.OtherFocusReason)
        mark = QtGui.QBrush(QtGui.QColor("#FFF4CC"))
        it.setBackground(0, mark)
        it.setBackground(1, mark)
        QtCore.QTimer.singleShot(1600, lambda i=it: (i.setBackground(0, QtGui.QBrush()), i.setBackground(1, QtGui.QBrush())))
        return True

    def _template_keys(self) -> Optional[set]:
        t = self.prj.cfg.get("template") or {}
        keys = t.get("inputs")
        if not keys:
            return None
        out = set(keys) | {e["key"] for e in EXTRA_INPUTS}
        if any(k.startswith("waterline.") for k in keys):
            out.add("waterline.mode")
        return out

    def _visible(self, key: str) -> bool:
        p = self.prj
        allowed = self._template_keys()
        if allowed is not None and key not in allowed and not key.startswith(("sweep.", "speed.")):
            return False
        if key == "speed.at_scale":
            return p.scale_ratio > 1.0 + 1e-12
        if key in SWEEP_KEYS:
            return self.curve.isChecked()
        if key in ("waterline.draft", "waterline.trim_deg"):
            return self._wl_mode == "draft"
        if key in ("waterline.draft_ap", "waterline.draft_fp"):
            return self._wl_mode == "ap_fp"
        if key == "waterline.displacement_t":
            return self._wl_mode == "displacement"
        spec = input_specs().get(key) or {}
        return tpl.visible(spec, p.cfg) if "show_if" in spec and not str(next(iter(spec["show_if"]))).startswith("waterline.") else True

    def _refresh_tree(self) -> None:
        p = self.prj
        w = p.cfg["fluids"]["water"]
        wt = str(w.get("type") or "own")
        set_silent(self.scale, p.scale_ratio)
        self.symmetry.blockSignals(True)
        self.symmetry.setCurrentIndex(max(0, self.symmetry.findData(str(p.cfg["domain"].get("symmetry", "half")).lower())))
        self.symmetry.blockSignals(False)
        self.water.blockSignals(True)
        self.water.setCurrentIndex(max(0, self.water.findData(wt if wt in tank.WATER_TYPES else "own")))
        self.water.blockSignals(False)
        set_silent(self.temperature, float(w.get("temperature_c") or 15.0))
        set_silent(self.density, float(p.rho))
        set_silent(self.viscosity, float(p.mu))
        wl_cfg = p.cfg.get("waterline") or {}
        if p.ap_fp is not None:
            self._wl_mode = "ap_fp"
        elif wl_cfg.get("mode") == "displacement":
            self._wl_mode = "displacement"
        elif wl_cfg.get("mode") == "draft" or self._wl_mode == "ap_fp":
            self._wl_mode = "draft"
        self.wl_mode.blockSignals(True)
        self.wl_mode.setCurrentIndex(max(0, self.wl_mode.findData(self._wl_mode)))
        self.wl_mode.blockSignals(False)
        loaded = p.hull is not None and p.full is not None
        if loaded:
            set_silent(self.draft, p.draft)
            set_silent(self.trim, float(p.trim_deg))
            if p.ap_fp is not None:
                set_silent(self.draft_ap, p.ap_fp[0])
                set_silent(self.draft_fp, p.ap_fp[1])
            else:
                set_silent(self.draft_ap, p.draft)
                set_silent(self.draft_fp, p.draft)
            if p.hyd:
                set_silent(self.disp, p.hyd.DISP / 1000.0)
        self.at_scale.blockSignals(True)
        self.at_scale.setCurrentIndex(max(0, self.at_scale.findData(str((p.cfg.get("speed") or {}).get("at_scale") or "model"))))
        self.at_scale.blockSignals(False)
        sp_cfg = p.cfg.get("speed") or {}
        if not self.unit.hasFocus():
            cfg_unit = "kn" if sp_cfg.get("speed_knots") is not None else ("Fn" if sp_cfg.get("froude") is not None else "m/s")
            set_silent(self.unit, cfg_unit)
        unit = self.unit.currentText()
        V = p.speed_ms
        set_silent(self.speed, max(0.001, self._in_unit(p.given_speed_ms if unit != "Fn" else V, unit)))
        sw = p.sweep_cfg()
        curve = bool(sw.get("enabled"))
        set_silent(self.curve, curve)
        if curve:
            set_silent(self.c_min, float(sw.get("speed_min", 0.0) or 0.0))
            set_silent(self.c_max, float(sw.get("speed_max", 0.0) or 0.0))
            set_silent(self.c_n, int(sw.get("n_speeds", 5) or 5))
        pc = p.propeller_cfg()
        disk = str(pc.get("model") or "none").lower() == "disk"
        set_silent(self.kind_sp, disk)
        set_silent(self.kind_res, not disk)
        set_silent(self.wake_tick, bool(pc.get("enabled", True)) or disk)
        self.wake_tick.setEnabled(not disk)
        ow = pc.get("open_water") or {}
        upd = str((p.cfg.get("powering") or {}).get("propeller_update") or "").lower()
        ow_src = str(ow.get("source") or "").lower()
        synth_summ = ow.get("synthesized_summary") if isinstance(ow.get("synthesized_summary"), dict) else None
        synth_note = ""
        if synth_summ and (upd == "synthesized_blade" or ow_src == "synthesized_blade"):
            fmt = self._format_synthesized_summary(synth_summ)
            if fmt:
                synth_note = f" Synthesized 3D blade: {fmt}."
        self.kind_lab.setText(
            ("The bare hull first (its resistance, the wake at the disk, every result of a resistance run), then the disk turns "
             "on and the rate of revolutions moves to the self-propulsion point; at a scale, the ship's powering follows. "
             "A full domain. Then the propeller design data from the self-propelled point." + synth_note) if disk else
            ("The towed hull's resistance; the disk measures the wake at the propeller plane, it does not push. Then the "
             "propeller design data from this resistance and wake." if pc.get("enabled", True) else
             "The towed hull's resistance only, without the wake at a propeller disk (the design data then use an estimated wake)."))
        for k, w in self.prop_editors.items():
            spec = input_specs().get(k) or {}
            if k == "propeller.placement":
                from hullres import features as feat

                v = feat.propeller_placement(pc)
            else:
                v = tpl.get_key(p.cfg, k, spec.get("default"))
            if isinstance(w, QtWidgets.QLineEdit):
                if not w.hasFocus():
                    w.setText("" if v is None else str(v))
                continue
            if isinstance(w, QtWidgets.QComboBox):
                i = w.findData(v if v is not None else spec.get("default"))
                w.blockSignals(True)
                w.setCurrentIndex(max(0, i))
                w.blockSignals(False)
            else:
                set_silent(w, v if v is not None else spec.get("default"))
        from hullres import sequencing

        sq = sequencing.settings(p.cfg)
        set_silent(self.seq, bool(sq["enabled"]))
        set_silent(self.seq_free, bool(sq["free_motion"]))
        free_ok, why = sequencing.free_motion_possible(p.cfg, sq)
        levels = sequencing.plan(p.cfg)
        if curve:
            self.seq_lab.setText("Not with a resistance curve: the curve is solved on one mesh.")
        elif sq["enabled"]:
            self.seq_lab.setText(f"{len(levels)} meshes with " + ", ".join(f"{r['factor']:.2g}" for r in levels) + " × the sizes chosen above, each started "
                                 f"from the last one's solution; the coarser ones stop once their drag has settled (at most {sq['level_iterations']} "
                                 "iterations), the last one runs the iterations above"
                                 + ("" if free_ok or not sq["free_motion"] else f". The hull stays fixed: {why}") + ".")
        else:
            self.seq_lab.setText("One mesh: the one chosen above.")
        if loaded:
            fn = p.froude
            regime = ("slow: friction dominates" if fn < 0.2 else ("the usual range of displacement ships" if fn < 0.35 else
                                                                 ("fast for a displacement hull" if fn <= tank.FROUDE_LIMIT else
                                                                  "beyond the displacement-speed limit of this set-up")))
            ship = f" · ship {tank.ship_speed(V, p.cfg):.4g} m/s" if p.scale_ratio > 1.0 + 1e-12 else ""
            self.speed_lab.setText(f"model {V:.4g} m/s · {na.ms_to_knots(V):.4g} kn · Fn {fn:.3f} ({regime}){ship}")
        else:
            self.speed_lab.setText("")
        for w_ in (self.draft, self.trim, self.draft_ap, self.draft_fp, self.disp, self.speed, self.unit, self.curve, self.wl_mode):
            w_.setEnabled(loaded)
        self.seq.setEnabled(loaded and not curve)
        self.seq_free.setEnabled(loaded and not curve and bool(sq["enabled"]))
        for k, it in self.items.items():
            it.setHidden(not self._visible(k))
        for g in self.group_items.values():
            g.setHidden(all(g.child(i).isHidden() for i in range(g.childCount())))

    def _refresh_values(self) -> None:
        p = self.prj
        lam = p.scale_ratio
        rows = []
        if p.hull is None or p.full is None:
            self.values.set_rows([("Hull", "not loaded")])
            self.fn_lab.setText("")
            return

        def both(v_model: float, unit: str = "m", digits: int = 4) -> str:
            return f"{v_model:.{digits}g} {unit}" + (f" (ship {v_model * lam:.{digits}g} {unit})" if lam > 1.0 + 1e-12 else "")

        b = p.full.bounds
        rows.append(("Scale used", "1 : 1, as the file" if lam <= 1.0 + 1e-12 else f"1 : {lam:g} (the model is 1/{lam:g} of the file)"))
        rows.append(("Length overall LOA", both(b[1, 0] - b[0, 0])))
        rows.append(("Beam B", both(b[1, 1] - b[0, 1])))
        rows.append(("Depth D", both(b[1, 2] - b[0, 2])))
        if p.hyd:
            rows.append(("Waterline length LWL", both(p.hyd.LWL)))
            rows.append(("Draught T", both(p.draft)))
            rows.append(("Trim", f"{float(p.trim_deg):.3f} deg (bow down +)"))
            if p.ap_fp is not None:
                rows.append(("Draughts at AP / FP", f"{p.ap_fp[0]:.4g} / {p.ap_fp[1]:.4g} m"))
            rows.append(("Displacement", f"{p.hyd.DISP / 1000.0:.5g} t"
                         + (f" (ship about {p.hyd.DISP / 1000.0 * lam ** 3:.5g} t in this water)" if lam > 1.0 + 1e-12 else "")))
            rows.append(("LCB", f"{p.hyd.LCB:.4g} m from midship ({p.hyd.LCB_pct:+.2f} % L)"))
        w = p.water
        wtxt = (f"{tank.WATER_NAMES.get(w['type'], w['type'])} at {float(w['temperature_c']):g} °C ({w.get('source')})"
                if w.get("type") in tank.TABLES else "own values")
        rows.append(("Water", wtxt))
        rows.append(("Density", f"{w['density']:.4f} kg/m³"))
        rows.append(("Viscosity", f"μ {w['viscosity']:.4e} Pa s · ν {w['kinematic_viscosity']:.4e} m²/s"))
        V = p.speed_ms
        rows.append(("Speed of the model", f"{V:.4g} m/s ({na.ms_to_knots(V):.4g} kn)"))
        if lam > 1.0 + 1e-12:
            vs = tank.ship_speed(V, p.cfg)
            rows.append(("Speed of the ship", f"{vs:.4g} m/s ({na.ms_to_knots(vs):.4g} kn)"))
        fn = p.froude
        rows.append(("Froude number Fn", f"{fn:.3f}" + ("  — above the limit" if fn > tank.FROUDE_LIMIT else "")))
        rows.append(("Reynolds number Re", f"{p.reynolds:.3g}"))
        side, why = tank.resolve_symmetry(p.cfg, p.full)
        rows.append(("Domain", f"{side} — {why}"))
        ow = p.propeller_cfg().get("open_water") or {}
        synth_summ = ow.get("synthesized_summary") if isinstance(ow.get("synthesized_summary"), dict) else None
        if synth_summ and (
            str((p.cfg.get("powering") or {}).get("propeller_update") or "").lower() == "synthesized_blade"
            or str(ow.get("source") or "").lower() == "synthesized_blade"
        ):
            fmt = self._format_synthesized_summary(synth_summ)
            if fmt:
                rows.append(("Synthesized 3D blade", fmt))
        self.values.set_rows(rows)
        self.fn_lab.setText(tank.froude_note(fn) or "")
