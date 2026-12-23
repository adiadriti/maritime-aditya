"""Mesh page and mesh quality / sizing helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from qtpy import QtWidgets
from qtpy.QtCore import Qt, Signal

from hullres import refine as refine_mod
from hullres import yplus as yp_mod

from ..state import Project
from ..widgets import Card, Expander, KeyValueTable, ScrollPanel, button, caption, flow, hbox, ispin, set_silent, spin, stack, title


def _load_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


QUALITY = {
    "coarse": {"label": "Coarse", "default": 1.41, "range": (2.0, 1.2), "say": "quick look, about a third of the cells"},
    "medium": {"label": "Medium", "default": 1.0, "range": (1.2, 0.85), "say": "the sizes derived for this hull"},
    "fine": {"label": "Fine", "default": 0.71, "range": (0.85, 0.5), "say": "final answer, about three times the cells"},
}


def quality_of(size_factor: float) -> str:
    sf = float(size_factor or 1.0)
    return "coarse" if sf > 1.2 + 1e-9 else ("fine" if sf < 0.85 - 1e-9 else "medium")


def quality_summary(prj) -> dict:
    """What the chosen mesh quality means for this hull and these speeds."""
    from hullres import autosize as az
    from hullres import units

    m = prj.cfg["mesh"]
    sf = float(m.get("size_factor", 1.0) or 1.0)
    out = {"quality": quality_of(sf), "size_factor": sf, "yplus_factor": float(m.get("yplus_factor", 1.0) or 1.0), "rows": []}
    if prj.full is None:
        return out
    L, g = prj.L, prj.g
    f = L / float(m.get("reference_length", 3.014)) if m.get("scale_with_length", True) else 1.0
    auto = bool(m.get("auto_size", True)) and bool(m.get("scale_with_length", True))
    feats = prj.features() or {}
    T_mid = float(feats.get("T_mid") or prj.T)
    B = float(prj.hyd.BWL) if prj.hyd else float(feats.get("B") or 0.1 * L)
    v_lo, v_hi = prj._speed_range()
    face, boi = m["face_size_ship"] * f, m["boi_size"] * f
    if auto:
        face = az.face_size(face, T_mid, B)[0]
        boi = max(az.boi_size(boi, prj.wave_speed(), g, float(m.get("cells_per_wavelength", az.N_LAMBDA)))[0], face)
    face, boi = face * sf, boi * sf

    def ln(x):
        return units.length(x, 3, L)

    rows = [
        ("Hull face size", f"{ln(face)}  (L / {L / face:.0f})"),
        ("Wave-zone cell size", f"{ln(boi)}  ({az.wavelength(v_hi, g) / boi:.0f} cells per wavelength at {v_hi:.3g} m/s)"),
    ]
    d = prj.prism_design()
    hp = m.get("hull_prisms", {}) or {}
    if d is not None and hp.get("enabled", False):
        out["yplus"], out["first_height"], out["layers"] = float(d.target_yplus), float(d.first_height), int(d.n_layers)
        rows.append(("First cell at the hull", f"{d.first_height * 1e3:.3g} mm, {d.n_layers} prism layers (growth {d.growth:g})"))
        zone = (
            "wall functions"
            if 30 <= d.target_yplus <= 300
            else ("wall resolved" if d.target_yplus < 5 else ("buffer layer: avoid" if d.target_yplus < 30 else "above the wall-function range"))
        )
        rows.append((f"Wall y+ at {d.speed:.3g} m/s", f"about {d.target_yplus:.0f}  ({zone})"))
        others = [
            (float(v), float(y))
            for v, y in (d.yplus_by_speed or {}).items()
            if abs(float(v) - float(d.speed)) > 2e-3 * max(1e-9, float(d.speed))
        ]
        if others:
            rows.append(("Wall y+ at the other speeds", ",  ".join(f"{y:.0f} at {v:.3g} m/s" for v, y in sorted(others))))
    else:
        rows.append(("First cell at the hull", "no prism layers on the hull (switched off in the detailed settings)"))
    est = None
    if prj.params is not None:
        try:
            from hullres import checks as chk

            base = float((prj.params.get("mesh_sizes") or {}).get("size_factor", 1.0) or 1.0)
            est = float(chk.estimate_cell_count(prj.params)["total"]) * (base / sf) ** 3
        except Exception:
            est = None
    out["cells"] = est
    rows.append(("Cells (estimate)", f"about {est / 1e6:.2f} million" if est else "press 'Estimate' (it runs the set-up checks once)"))
    out["rows"] = rows
    return out


def effective_size_rows(prj) -> list:
    """The sizes the hydro stage will use for this hull and these speeds, each with the rule that set it."""
    from hullres import autosize as az
    from hullres import units

    m = prj.cfg["mesh"]
    L, g = prj.L, prj.g
    f = L / float(m.get("reference_length", 3.014)) if m.get("scale_with_length", True) else 1.0
    sf = float(m.get("size_factor", 1.0) or 1.0)
    auto = bool(m.get("auto_size", True)) and bool(m.get("scale_with_length", True))
    v_lo, v_hi = prj._speed_range()
    v_size = prj.sizing_speed()
    feats = prj.features() or {}
    T_mid = float(feats.get("T_mid") or prj.T)
    B = float(prj.hyd.BWL) if prj.hyd else float(feats.get("B") or 0.1 * L)
    face, boi, mn, h1 = m["face_size_ship"] * f, m["boi_size"] * f, m["min_size"] * f, m["prism_first_height"] * f
    why = {k: "length-scaled" for k in ("face", "boi", "min", "h1")}
    if auto:
        face, why["face"] = az.face_size(face, T_mid, B)
        v_wave = prj.wave_speed()
        boi, why["boi"] = az.boi_size(boi, v_wave, g, float(m.get("cells_per_wavelength", az.N_LAMBDA)))
        boi = max(boi, face)
        mn, why["min"] = az.min_size(mn, face, feats)
        h1, why["h1"] = az.fs_first_height(h1, v_wave, g)
    d = prj.domain_cfd()
    n_fs, band, why_band = az.fs_layers(
        h1 * sf, int(m["prism_layers"]), float(m["prism_growth"]), v_size,
        d["z_top"] if auto else float("inf"), T_mid if auto else float("inf"), g,
        fraction=float(m.get("prism_band_fraction_of_head", 0.44)), adapt=bool(m.get("adapt_prism_band_to_speed", True)),
    )
    head = az.head(v_size, g)
    lam = az.wavelength(v_lo, g)

    def ln(x):
        return units.length(x, 3, L)

    rows = [
        ("Sizing", "automatic (from the hull and the speed range)" if auto else "length-scaled values only (mesh.auto_size off)"),
        ("Scale factor L / 3.014", f"{f:.4g}" + (f" × size factor {sf:g}" if abs(sf - 1.0) > 1e-9 else "")),
        ("Hull face size", f"{ln(face * sf)} = L/{L / (face * sf):.0f}: {why['face']}"),
        ("Smallest / largest surface size", f"{ln(mn * sf)} / {ln(m['max_size'] * f * sf)}: {why['min']}"),
        ("Wave-zone cell size", f"{ln(boi * sf)}: {why['boi']}"),
        ("Cells per wavelength at the highest speed", f"{az.wavelength(v_hi, g) / (boi * sf):.0f} (wavelength {ln(az.wavelength(v_hi, g))} at {v_hi:.3g} m/s)"),
        ("Cells per wavelength at the lowest speed", f"{lam / (boi * sf):.0f} (wavelength {ln(lam)} at {v_lo:.3g} m/s)"),
        ("Free-surface first cell height", f"{ln(h1 * sf)}: {why['h1']}"),
        ("Free-surface band each side", f"{n_fs} layers, {ln(band)}: {why_band}"),
        ("Sizing speed / bow rise V²/2g", f"{v_size:.4g} m/s / {ln(head)} (band / rise {band / head:.2f})" if head > 0 else f"{v_size:.4g} m/s"),
        ("Domain top / bottom", f"{d['z_top']:+.4g} m ({d['derivation']['z_top']}) / {d['z_bottom']:+.4g} m ({d['derivation']['z_bottom']})"),
        ("Outflow", f"{d['x_out']:+.4g} m: {d['derivation']['x_out']}"),
    ]
    for b in prj.bois:
        rows.append((f"Refinement box {b.name}", ln(b.size_mesh) + (" (derived: follows the hull)" if getattr(b, "auto", False) else " (yours)")))
    tr = feats.get("transom") or {}
    if auto and m.get("auto_bois", True) and tr.get("present") and tr.get("immersed"):
        rows.append(("Added at the hydro stage", "a box behind the immersed transom"
                     + (", a box around the propeller disk" if prj.propeller_cfg().get("enabled") else "")))
    return rows


class MeshPanel(ScrollPanel):
    requestRun = Signal(list)       # stages
    requestCheck = Signal()         # run the set-up checks once (the cell estimate needs them)
    requestShowMesh = Signal(list)  # the surfaces of the generated mesh to draw in the 3-D view
    requestHideMesh = Signal()

    def __init__(self, prj: Project, parent=None):
        super().__init__(parent)
        self.prj = prj
        self.add(title("Mesh", "Choose how fine the mesh is; every size follows the hull and the speed. All the detailed settings are folded below."))
        q = Card("Mesh quality")
        q.widget_row(caption("Coarse, medium or fine sets every cell size together. The level moves the choice finer or coarser inside its class; "
                             "the first cell at the hull, and with it the wall y+ at the speed the mesh is sized for, follows at once."))
        self.q_group = QtWidgets.QButtonGroup(self)
        self.q_group.setExclusive(True)
        self.q_buttons = {}
        for key in ("coarse", "medium", "fine"):
            b = button(QUALITY[key]["label"], checkable=True, tip=f"{QUALITY[key]['label']} mesh: {QUALITY[key]['say']}")
            b.setMinimumWidth(96)
            self.q_group.addButton(b)
            self.q_buttons[key] = b
            b.clicked.connect(lambda _c=False, k=key: self._set_quality(k))
        q.widget_row(flow(*self.q_buttons.values()))
        self.q_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.q_slider.setRange(0, 100)
        self.q_slider.setPageStep(10)
        self.q_slider.setToolTip("Left: coarser (fewer cells, faster). Right: finer (more cells, slower). Click it first; the wheel then moves it.")
        self.q_slider.valueChanged.connect(self._level_moved)
        lo_l, hi_l = QtWidgets.QLabel("coarser"), QtWidgets.QLabel("finer")
        for lab in (lo_l, hi_l):
            lab.setObjectName("hint")
        q.row("Level", hbox(lo_l, self.q_slider, hi_l))
        self.q_say = QtWidgets.QLabel("")
        self.q_say.setWordWrap(True)
        q.widget_row(self.q_say)
        self.q_table = KeyValueTable(headers=("For this hull", "With this choice"))
        self.q_table.setMinimumHeight(190)
        q.widget_row(self.q_table)
        q.widget_row(hbox(button("Generate mesh", lambda: self.requestRun.emit(["hydro", "check", "geometry", "mesh"]),
                                 primary=True, tip="hydro → check → geometry → mesh"),
                          button("Estimate", self.requestCheck.emit, tip="Run the set-up checks once: they give the cell estimate shown above"),
                          stretch_last=True))
        self.mesh_lab = QtWidgets.QLabel("no mesh yet")
        self.mesh_lab.setWordWrap(True)
        q.widget_row(self.mesh_lab)
        self.add(q)

        lk = Card("Look at the mesh")
        lk.view_only = True
        lk.widget_row(caption("When the mesh is generated it can be drawn in the 3-D view before anything is solved: the surface mesh on the hull "
                              "and two cuts through the volume mesh, the centre plane and the still-water plane. Look for thin layers at the hull "
                              "and at the water surface, fine cells around the hull and behind it, and a smooth growth of the cells away from them."))
        self.mv_boxes = {}
        for key, label, on in (("hull", "hull surface", True), ("centre", "centre plane", True), ("water", "still-water plane", True), ("outer", "outer boundaries", False)):
            cb = QtWidgets.QCheckBox(label)
            cb.setChecked(on)
            cb.toggled.connect(lambda _v: self._mesh_boxes_changed())
            self.mv_boxes[key] = cb
        lk.row("Draw", flow(*self.mv_boxes.values()))
        self.mv_show = button("Show the mesh", self.show_mesh, primary=True,
                              tip="Read the mesh file of the output folder and draw the ticked surfaces with their cell edges")
        self.mv_hide = button("Hide the mesh", self.requestHideMesh.emit, tip="Back to the hull, the domain and the refinement boxes")
        lk.widget_row(hbox(self.mv_show, self.mv_hide, stretch_last=True))
        self.mv_lab = QtWidgets.QLabel("No mesh yet: generate it first.")
        self.mv_lab.setWordWrap(True)
        lk.widget_row(self.mv_lab)
        self.mesh_view_on = False
        self.add(lk)

        c = Card("Sizes (metres, before scaling)")
        c.widget_row(caption("Base values for the 3.014 m reference hull. They are scaled with the length of your hull and tightened by the "
                             "hull and the speeds: the card 'Effective sizes for this hull' below shows what will be used and why."))
        self.fields = {}
        for key, label, lo, hi, dec in (
            ("min_size", "Surface min size", 1e-5, 10, 4),
            ("max_size", "Surface max size", 1e-4, 100, 4),
            ("face_size_ship", "Hull face size", 1e-5, 10, 4),
            ("boi_size", "Default BOI size", 1e-4, 100, 4),
            ("prism_first_height", "Free-surface prism first height", 1e-6, 1, 5),
            ("growth_rate", "Growth rate", 1.01, 2, 2),
            ("curvature_normal_angle", "Curvature normal angle [°]", 1, 90, 1),
            ("prism_growth", "Free-surface prism growth", 1.0, 2, 3),
        ):
            s = spin(lo, hi, 0.001 if dec >= 3 else 0.1, dec)
            s.valueChanged.connect(lambda v, k=key: self._set(k, v))
            c.row(label, s)
            self.fields[key] = s
        self.prism_layers = ispin(1, 200)
        self.prism_layers.valueChanged.connect(lambda v: self._set("prism_layers", int(v)))
        c.row("Free-surface prism layers", self.prism_layers)
        self.scale = QtWidgets.QCheckBox("scale sizes with LWL / 3.014 m")
        self.scale.toggled.connect(lambda v: self._set("scale_with_length", bool(v)))
        c.widget_row(self.scale)
        self.finer = QtWidgets.QCheckBox("imprint the midplane_finer band (workshop; half domain only)")
        self.finer.toggled.connect(lambda v: self._set("midplane_finer", bool(v)))
        c.widget_row(self.finer)
        self.procs = ispin(1, 1024)
        self.procs.valueChanged.connect(lambda v: self._set("processor_count", int(v)))
        c.row("Meshing processes", self.procs)
        self.add(c)

        y = Card("Prism-layer calculator — hull y+ at the sizing speed")
        self.hp_on = QtWidgets.QCheckBox("grow prism layers on the hull (first height from the target y+ at the top speed)")
        y.widget_row(self.hp_on)
        self.hp_target = spin(0.1, 2000.0, 5.0, 1)
        self.hp_layers = ispin(0, 60)
        self.hp_growth = spin(1.01, 2.0, 0.05, 2)
        y.row("Target y+", self.hp_target)
        self.hp_exact = QtWidgets.QCheckBox("use exactly this target y+ (no change for the Reynolds number or the mesh quality)")
        y.widget_row(self.hp_exact)
        self.hp_reco = caption("")
        y.widget_row(self.hp_reco)
        y.widget_row(hbox(button("Use recommended", self._use_recommended_yplus,
                                 tip="Set the target y+ recommended for this hull and its speeds, and keep it exactly"), stretch_last=True))
        y.row("Layers (0 = choose from the boundary layer)", self.hp_layers)
        y.row("Growth rate", self.hp_growth)
        self.hp_first = spin(0.0, 1e3, 0.01, 4, "mm")
        self.hp_first.setSpecialValueText("from y+")
        y.row("First height override", self.hp_first)
        self.hp_table = KeyValueTable()
        self.hp_table.setMinimumHeight(330)
        y.widget_row(self.hp_table)
        self.hp_notes = QtWidgets.QLabel("")
        self.hp_notes.setObjectName("warn")
        self.hp_notes.setWordWrap(True)
        y.widget_row(self.hp_notes)
        y.widget_row(caption("Flat-plate estimate: u_tau = V √(C_F/2) with the ITTC-57 line; first height = 2 y+ ν / u_tau. Sized for the highest sweep speed, "
                             "so every lower speed stays below the target. y+ < 1 resolves the wall, 30–300 uses wall functions; 5–30 is the buffer layer."))
        self.add(y)

        a = Card("Interface adaption (steady)")
        self.ad_on = QtWidgets.QCheckBox("refine the mesh at the air/water interface during the run (predefined VOF criterion)")
        a.widget_row(self.ad_on)
        self.ad_freq = ispin(5, 5000, 10)
        self.ad_level = ispin(1, 4)
        self.ad_min = spin(0.0, 1e3, 0.05, 3, "mm")
        self.ad_min.setSpecialValueText("auto (½ h1)")
        self.ad_stop = ispin(0, 200000, 100)
        self.ad_stop.setSpecialValueText("never")
        a.row("Every N iterations", self.ad_freq)
        a.row("Maximum refinement level", self.ad_level)
        a.row("Minimum cell length", self.ad_min)
        a.row("Freeze the mesh after iteration", self.ad_stop)
        a.widget_row(caption("Off by default: the prism band already resolves the free surface. Switch it on for steep bow waves or a coarse first mesh; "
                             "no transient run is involved — the adaption happens between pseudo-transient iterations."))
        self.add(a)

        b = Card("Numerical beach (before the outlet)")
        self.beach_on = QtWidgets.QCheckBox("damp the waves before the outlet so that they leave without coming back")
        b.widget_row(self.beach_on)
        self.beach_len = spin(0.5, 5.0, 0.25, 2)
        b.row("Length in wavelengths", self.beach_len)
        self.beach_note = caption("")
        b.widget_row(self.beach_note)
        self.add(b)

        r = Card("Mesh refinement study (coarse / medium / fine, GCI)")
        self.ref_table = QtWidgets.QTableWidget(3, 4)
        self.ref_table.setHorizontalHeaderLabels(["Run", "Level", "Size factor", "Cells (estimate)"])
        self.ref_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.ref_table.verticalHeader().setVisible(False)
        self.ref_table.setMinimumHeight(140)
        self.ref_table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        r.widget_row(self.ref_table)
        r.widget_row(hbox(button("Run refinement study", lambda: self.requestRun.emit(["hydro", "check", "geometry", "refine", "report"]),
                                 primary=True, tip="hydro → check → geometry → mesh / solve / post per level → report"), stretch_last=True))
        r.widget_row(caption("Every isotropic size is multiplied by the level factor (√2 between levels, the ITTC recommendation); the hull prism first height "
                             "stays fixed so y+ does not change. The observed order, the Richardson-extrapolated C_T and the GCI appear on the Results page."))
        self.scaled = KeyValueTable()
        self.scaled.setMinimumHeight(260)
        sc = Card("Effective sizes for this hull")
        sc.widget_row(self.scaled)
        for i, card in enumerate((sc, c, y, a, r)):
            if i % 2 == 1:
                card.set_fill("cream")
        self.detail = Expander(
            "All mesh settings in detail",
            stack(sc, c, y, a, r),
            note="Sizes, hull prism layers and y+, interface adaption, refinement study. Folded by default: the quality above sets them "
            "together. Open this to see the size every rule gave for this hull, or to change a single value.",
        )
        self.add(self.detail)
        self.finish()

        self.hp_on.toggled.connect(lambda v: self._set_hp("enabled", bool(v)))
        self.hp_target.valueChanged.connect(lambda v: self._set_hp("target_yplus", float(v)))
        self.hp_exact.toggled.connect(lambda v: self._set_hp("target_mode", "exact" if v else "auto"))
        self.hp_layers.valueChanged.connect(lambda v: self._set_hp("layers", int(v) or None))
        self.hp_growth.valueChanged.connect(lambda v: self._set_hp("growth", float(v)))
        self.hp_first.valueChanged.connect(lambda v: self._set_hp("first_height", (float(v) / 1000.0) if v > 0 else None))
        self.ad_on.toggled.connect(lambda v: self._set_ad("enabled", bool(v)))
        self.beach_on.toggled.connect(lambda v: self._set_beach("enabled", bool(v)))
        self.beach_len.valueChanged.connect(lambda v: self._set_beach("wavelengths", float(v)))
        self.ad_freq.valueChanged.connect(lambda v: self._set_ad("frequency", int(v)))
        self.ad_level.valueChanged.connect(lambda v: self._set_ad("max_level", int(v)))
        self.ad_min.valueChanged.connect(lambda v: self._set_ad("min_cell_length", (float(v) / 1000.0) if v > 0 else None))
        self.ad_stop.valueChanged.connect(lambda v: self._set_ad("stop_after_iteration", int(v) or None))
        self.ref_table.itemChanged.connect(self._ref_changed)
        self._editing = False
        prj.changed.connect(self.refresh)
        self.refresh("")

    def _yplus_recommendation(self) -> Optional[dict]:
        prj = self.prj
        if prj.full is None or prj.speed_ms <= 0:
            return None
        try:
            speeds = list(prj.sweep_speeds() or [prj.speed_ms]) + [prj.sizing_speed()]
            cb = getattr(prj.hyd, "CB", None) if prj.hyd is not None else None
            return yp_mod.recommend_yplus(speeds, prj.L, prj.rho, prj.mu, features=prj.features() or {}, cb=cb)
        except Exception:
            return None

    def _use_recommended_yplus(self) -> None:
        rec = self._yplus_recommendation()
        if rec is None:
            self.hp_reco.setText("Load a hull and set a speed first.")
            return
        hp = self.prj.cfg["mesh"].setdefault("hull_prisms", {})
        hp.update({"enabled": True, "target_yplus": round(float(rec["recommended"]), 1), "target_mode": "exact", "first_height": None})
        self.prj.touch("mesh")

    def _apply_factor(self, sf: float) -> None:
        m = self.prj.cfg["mesh"]
        m["size_factor"] = round(float(sf), 3)
        m["yplus_factor"] = round(float(sf), 3)
        m["quality"] = quality_of(m["size_factor"])
        self.prj.touch("mesh")

    def _set_quality(self, key: str) -> None:
        self._apply_factor(QUALITY[key]["default"])

    def _level_moved(self, pos: int) -> None:
        key = quality_of(float(self.prj.cfg["mesh"].get("size_factor", 1.0) or 1.0))
        hi, lo = QUALITY[key]["range"]
        self._apply_factor(hi - (hi - lo) * pos / 100.0)

    def _refresh_quality(self) -> None:
        s = quality_summary(self.prj)
        key, sf = s["quality"], s["size_factor"]
        for k, b in self.q_buttons.items():
            set_silent(b, k == key)
        hi, lo = QUALITY[key]["range"]
        set_silent(self.q_slider, int(round(100.0 * (hi - min(max(sf, lo), hi)) / (hi - lo))))
        self.q_say.setText(
            f"<b>{QUALITY[key]['label']}</b> — {QUALITY[key]['say']}. Size factor {sf:.2f}: every cell edge is {sf:.2f} times the size "
            f"derived for this hull, which gives about {1.0 / sf ** 3:.2g} times the cells of the medium mesh."
        )
        self.q_table.set_rows(s["rows"])

    def _set(self, key, value):
        self.prj.cfg["mesh"][key] = value
        self.prj.touch("mesh")

    def _set_hp(self, key, value):
        self.prj.cfg["mesh"].setdefault("hull_prisms", {})[key] = value
        self.prj.touch("mesh")

    def _set_ad(self, key, value):
        self.prj.cfg["solver"].setdefault("interface_adaption", {})[key] = value
        self.prj.touch("mesh")

    def _set_beach(self, key, value):
        self.prj.cfg["solver"].setdefault("numerical_beach", {})[key] = value
        self.prj.touch("mesh")

    def _beach_text(self) -> str:
        try:
            from hullres.scene_words import beach_words
            from hullres.solver_pyfluent import beach_extent

            params = getattr(self.prj, "params", None)
            if not params or "domain" not in params:
                return ("Its length is the number of Kelvin wavelengths set here (2 π V² / g at the speed the mesh is sized for), but at most "
                        "half the water between the stern and the outlet. Load a hull to see where it goes.")
            e = beach_extent(params, self.prj.cfg)
            return ("For this hull and speed: " + beach_words(e)
                    + ". Fluent 2026 R1 sets the length itself (two of its own wavelengths, computed from the inflow, before the outlet); "
                    "the set-up log gives the beach it applied.")
        except Exception:
            return "Its length is the number of Kelvin wavelengths set here, but at most half the water between the stern and the outlet."

    def _ref_changed(self, item):
        if self._editing:
            return
        ref = self.prj.cfg["mesh"].setdefault("refinement", {"levels": dict(refine_mod.DEFAULT_LEVELS), "run_levels": ["coarse", "medium", "fine"]})
        levels, run = {}, []
        for i in range(self.ref_table.rowCount()):
            name = self.ref_table.item(i, 1).text().strip()
            try:
                f = float(self.ref_table.item(i, 2).text())
            except (ValueError, AttributeError):
                continue
            levels[name] = f
            if self.ref_table.item(i, 0).checkState() == Qt.Checked:
                run.append(name)
        ref["levels"], ref["run_levels"] = levels, run
        self.prj.touch("mesh")

    def refresh(self, what: str = ""):
        if what not in ("mesh", "waterline", "hull", "config", "speed", "sweep", "domain", ""):
            return
        m = self.prj.cfg["mesh"]
        for k, s in self.fields.items():
            set_silent(s, float(m.get(k, 0)))
        set_silent(self.prism_layers, int(m["prism_layers"]))
        set_silent(self.scale, bool(m.get("scale_with_length", True)))
        set_silent(self.finer, bool(m.get("midplane_finer", True)) and not self.prj.full_domain)
        self.finer.setEnabled(not self.prj.full_domain)
        set_silent(self.procs, int(m.get("processor_count", 8)))
        hp = m.get("hull_prisms", {}) or {}
        set_silent(self.hp_on, bool(hp.get("enabled", False)))
        set_silent(self.hp_target, float(hp.get("target_yplus", 50.0)))
        set_silent(self.hp_exact, str(hp.get("target_mode", "auto")).lower() == "exact")
        rec = self._yplus_recommendation()
        self.hp_reco.setText(yp_mod.recommendation_text(rec) if rec else "Load a hull and set a speed: the y+ recommended for it appears here.")
        set_silent(self.hp_layers, int(hp.get("layers") or 0))
        set_silent(self.hp_growth, float(hp.get("growth", 1.2)))
        set_silent(self.hp_first, float(hp.get("first_height") or 0.0) * 1000.0)
        ia = self.prj.cfg["solver"].get("interface_adaption", {}) or {}
        set_silent(self.ad_on, bool(ia.get("enabled", False)))
        set_silent(self.ad_freq, int(ia.get("frequency", 100)))
        set_silent(self.ad_level, int(ia.get("max_level", 2)))
        set_silent(self.ad_min, float(ia.get("min_cell_length") or 0.0) * 1000.0)
        set_silent(self.ad_stop, int(ia.get("stop_after_iteration") or 0))
        for w in (self.ad_freq, self.ad_level, self.ad_min, self.ad_stop):
            w.setEnabled(self.ad_on.isChecked())
        nb = self.prj.cfg["solver"].get("numerical_beach", {}) or {}
        set_silent(self.beach_on, bool(nb.get("enabled", True)))
        set_silent(self.beach_len, float(nb.get("wavelengths", 2.0)))
        self.beach_len.setEnabled(self.beach_on.isChecked())
        self.beach_note.setText(self._beach_text() if self.beach_on.isChecked() else "Off: the waves reach the outlet as they are; some come back into the domain.")
        self._refresh_refinement()
        self._refresh_quality()
        if self.prj.full is None:
            self.scaled.set_rows([])
            self.hp_table.set_rows([])
            return
        self.scaled.set_rows(effective_size_rows(self.prj))
        d = self.prj.prism_design()
        if d is None:
            self.hp_table.set_rows([])
            return
        self.hp_table.set_rows(yp_mod.calculator_table(d))
        self.hp_notes.setText("  ·  ".join(d.notes))

    def _refresh_refinement(self):
        ref = self.prj.cfg["mesh"].get("refinement", {}) or {}
        levels = ref.get("levels") or dict(refine_mod.DEFAULT_LEVELS)
        run = ref.get("run_levels") or list(levels)
        self._editing = True
        try:
            self.ref_table.setRowCount(len(levels))
            est = None
            if self.prj.full is not None and self.prj.params is not None:
                try:
                    from hullres import checks as chk

                    est = chk.estimate_cell_count(self.prj.params)["total"]
                except Exception:
                    est = None
            for i, (name, fac) in enumerate(sorted(levels.items(), key=lambda t: -t[1])):
                chk_item = QtWidgets.QTableWidgetItem("")
                chk_item.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
                chk_item.setCheckState(Qt.Checked if name in run else Qt.Unchecked)
                self.ref_table.setItem(i, 0, chk_item)
                self.ref_table.setItem(i, 1, QtWidgets.QTableWidgetItem(name))
                self.ref_table.setItem(i, 2, QtWidgets.QTableWidgetItem(f"{fac:.4g}"))
                cells = QtWidgets.QTableWidgetItem(f"~{est / fac**3 / 1e6:.2f} M" if est else "run the hydro stage / checks for an estimate")
                cells.setFlags(Qt.ItemIsEnabled)
                self.ref_table.setItem(i, 3, cells)
        finally:
            self._editing = False

    def mesh_groups(self) -> list:
        return [k for k, cb in self.mv_boxes.items() if cb.isChecked()]

    def show_mesh(self) -> None:
        self.requestShowMesh.emit(self.mesh_groups())

    def _mesh_boxes_changed(self) -> None:
        if self.mesh_view_on:
            self.requestShowMesh.emit(self.mesh_groups())

    def set_mesh_view(self, text: str, shown: Optional[bool] = None) -> None:
        self.mv_lab.setText(text)
        if shown is not None:
            self.mesh_view_on = bool(shown)

    def show_mesh_manifest(self, path: Path) -> None:
        man = _load_json(path)
        if not man:
            self.mesh_lab.setText(f"mesh manifest: {path}")
            return
        hp = man.get("hull_prisms") or {}
        self.mesh_lab.setText(
            f"mesh: {man.get('mesh_file')} · cells {man.get('cell_count') or '?'} · "
            + (f"hull prisms {hp.get('layers')} × {hp.get('first_height_m', 0)*1e3:.3g} mm (y+ {hp.get('target_yplus')})"
               if hp.get("enabled") else "no hull prisms")
        )
