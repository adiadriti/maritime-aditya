"""Domain & BOI set-up page: symmetry, domain extents, bodies of influence and propeller plane."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from qtpy import QtWidgets
from qtpy.QtCore import Qt, Signal

try:
    from hullres import propeller as pr_mod
except ImportError:  # pragma: no cover - defensive fallback
    pr_mod = None  # type: ignore[assignment]

from ..state import Project
from ..widgets import Card, ScrollPanel, button, caption, flow, hbox, hint, ispin, set_silent, spin, title

DOMAIN_PRESETS = {
    "workshop": {"upstream_L": 0.5, "downstream_L": 1.0, "half_width_L": 1.5, "depth_T": 5.0, "air_height_T": 1.0},
    "ittc": {"upstream_L": 1.5, "downstream_L": 3.0, "half_width_L": 2.0, "depth_T": 8.0, "air_height_T": 1.5},
}

PROP_ARRANGEMENTS = ["one, on the centre line", "two, mirrored (twin screws)"]

SP_MODE_CHOICES = [
    ("Towed bare hull (nominal wake extraction only)", "none"),
    ("Working disk — Synthesized 3D Blade (from Blade design)", "synthesized_blade"),
    ("Working disk — Auto-redesigned after bare hull (B-series)", "after_bare_hull"),
    ("Working disk — As configured open-water curve", "given"),
]


def _set_combo_data_silent(cb: QtWidgets.QComboBox, data_val: str) -> None:
    cb.blockSignals(True)
    try:
        idx = cb.findData(data_val)
        if idx >= 0:
            cb.setCurrentIndex(idx)
    finally:
        cb.blockSignals(False)


def _format_synth_blade_summary(summ: Dict[str, Any]) -> str:
    """Format concise ``Z``, ``D``, ``AE/A0``, ``P/D(0.7R)``, and ``η_0`` summary line."""
    parts = []
    if summ.get("Z") is not None:
        parts.append(f"Z = {int(summ['Z'])}")
    d_val = summ.get("D_m")
    if d_val is None:
        d_val = summ.get("D_ship_m") if summ.get("D_ship_m") is not None else (summ.get("D") if summ.get("D") is not None else summ.get("diameter"))
    if d_val is not None:
        parts.append(f"D = {float(d_val):.3f} m")
    if summ.get("AE_A0") is not None:
        parts.append(f"AE/A0 = {float(summ['AE_A0']):.3f}")
    pd_val = summ.get("P_D_07") if summ.get("P_D_07") is not None else (summ.get("P_D_07R") if summ.get("P_D_07R") is not None else summ.get("P_D"))
    if pd_val is not None:
        parts.append(f"P/D(0.7R) = {float(pd_val):.3f}")
    eta_val = summ.get("eta_0") if summ.get("eta_0") is not None else summ.get("eta0")
    if eta_val is not None:
        parts.append(f"η_0 = {float(eta_val):.3f}")
    return ", ".join(parts) if parts else "loaded"


def _fallback_inject_synthesized_blade_into_cfg(
    cfg: dict,
    res_or_path: Any,
    *,
    out_dir: Optional[Path] = None,
    enable_self_propulsion: bool = True,
) -> Dict[str, Any]:
    """Defensive fallback matching ``hullres.propeller.inject_synthesized_blade_into_cfg``."""
    del out_dir
    if isinstance(res_or_path, (str, Path)):
        res_path = Path(res_or_path)
        data = json.loads(res_path.read_text(encoding="utf-8"))
        source_file = str(res_path)
    elif hasattr(res_or_path, "as_dict"):
        data = res_or_path.as_dict()
        source_file = ""
    elif isinstance(res_or_path, dict):
        data = res_or_path
        source_file = str(data.get("result_file") or "")
    else:
        raise TypeError(f"Unsupported synthesized blade source: {type(res_or_path)!r}")

    geom = data.get("geometry_running") or data.get("geometry") or {}
    gsum = geom.get("summary") or {}
    spec = data.get("spec") or {}
    ll = data.get("lifting_line") or {}
    bem = data.get("bem3d_steady") or {}

    Z = int(gsum.get("Z") or geom.get("Z") or spec.get("Z") or data.get("Z") or 4)
    D_ship = float(gsum.get("D_m") or geom.get("D_m") or spec.get("D_m") or data.get("D_m") or data.get("D") or 0.15)
    lam = max(float((cfg.get("hull") or {}).get("scale_ratio") or 1.0), 1.0)
    d_model = float(data["D_model_m"]) if data.get("D_model_m") is not None else (D_ship / lam if lam > 1.0 + 1e-9 else D_ship)
    hub_ratio = float(gsum.get("hub_ratio") or geom.get("hub_ratio") or spec.get("hub_ratio") or data.get("hub_ratio") or 0.18)
    ae_a0 = float(gsum.get("AE_A0") or geom.get("AE_A0") or ll.get("AE_A0") or data.get("AE_A0") or 0.55)
    pd_07 = float(gsum.get("P_D_07") or geom.get("P_D_07") or ll.get("P_D_07") or data.get("P_D_07") or data.get("P_D") or 1.0)
    eta_0 = float(bem.get("eta_0") or ll.get("eta_0") or data.get("eta_0") or 0.65)

    ow_curve = bem.get("open_water_curve") or ll.get("open_water_curve") or data.get("open_water_curve") or data.get("open_water") or {}
    table_rows = None
    if isinstance(ow_curve, dict):
        if ow_curve.get("table"):
            table_rows = [[float(r[0]), float(r[1]), float(r[2])] for r in ow_curve["table"]]
        elif ow_curve.get("J") and ow_curve.get("KT") and ow_curve.get("KQ"):
            table_rows = [[float(j), float(kt), float(kq)] for j, kt, kq in zip(ow_curve["J"], ow_curve["KT"], ow_curve["KQ"])]
    if not table_rows and pr_mod is not None and hasattr(pr_mod, "bseries"):
        ow_bs = pr_mod.bseries(max(2, min(7, Z)), max(0.30, min(1.05, ae_a0)), max(0.50, min(1.40, pd_07)), strict=False)
        table_rows = [[float(j), float(kt), float(kq)] for j, kt, kq in zip(ow_bs.J, ow_bs.KT, ow_bs.KQ)]

    radial_loading: Optional[Dict[str, list]] = None
    stations = geom.get("stations") or []
    if stations and isinstance(stations, list) and isinstance(stations[0], dict) and "r_over_R" in stations[0]:
        xr = [float(s["r_over_R"]) for s in stations]
        gam = [abs(float(s.get("gamma_m2s", 1.0))) for s in stations]
        radial_loading = {
            "r_over_R": xr,
            "dT_dr_weights": [r_i * g_i for r_i, g_i in zip(xr, gam)],
            "dQ_dr_weights": [(r_i * r_i) * g_i for r_i, g_i in zip(xr, gam)],
        }
    elif isinstance(data.get("radial_loading"), dict):
        radial_loading = dict(data["radial_loading"])

    pcfg = cfg.setdefault("propeller", {})
    pcfg["hub_ratio"] = round(hub_ratio, 4)
    if pcfg.get("placement") == "absolute" or pcfg.get("diameter") is not None:
        pcfg["diameter"] = round(d_model, 6)
        pcfg["hub_diameter"] = round(d_model * hub_ratio, 6)
    if enable_self_propulsion:
        pcfg["enabled"] = True
        pcfg["model"] = "disk"
        cfg.setdefault("powering", {})["propeller_update"] = "synthesized_blade"

    ow = pcfg.setdefault("open_water", {})
    ow["source"] = "synthesized_blade"
    ow["Z"] = Z
    ow["AE_A0"] = round(ae_a0, 4)
    ow["P_D"] = round(pd_07, 4)
    if table_rows:
        ow["table"] = table_rows
    if radial_loading:
        ow["radial_loading"] = radial_loading

    summary = {
        "Z": Z,
        "D_m": D_ship,
        "D_model_m": d_model,
        "hub_ratio": hub_ratio,
        "AE_A0": ae_a0,
        "P_D_07": pd_07,
        "eta_0": eta_0,
        "result_file": source_file,
    }
    ow["synthesized_summary"] = summary
    return summary


def _register_domain_card_help() -> None:
    """Register '?' card help entries for the self-propulsion mode & synthesized blade controls."""
    extra_items = [
        (
            "Self-propulsion mode",
            "",
            "Selects whether the hull is towed bare (nominal wake extraction only) or self-propelled by a working actuator disk "
            "driven by a synthesized 3D blade, an auto-redesigned Wageningen B-series propeller, or the configured open-water curve.",
        ),
        (
            "LOAD SYNTHESIZED 3D BLADE FROM RUN",
            "",
            "Loads propeller_design_result.json from <work_dir>/blade_design and injects its open-water K_T/K_Q curve, geometry, "
            "and custom radial circulation loading G(r) into the Hull VOF self-propulsion solver.",
        ),
    ]
    try:
        from .. import help as _help_mod
        from .. import help_data as _help_data

        card_key = "PROPELLER PLANE (NOMINAL WAKE)"
        for items_map in (_help_data.SETUP_ITEMS, _help_data.ITEMS, _help_mod.ITEMS):
            cur = list(items_map.get(card_key) or [])
            have = {r[0] for r in cur}
            items_map[card_key] = cur + [r for r in extra_items if r[0] not in have]
    except Exception:
        pass


_register_domain_card_help()


class DomainPanel(ScrollPanel):
    """Domain extents (as multiples of L and T) and the list of bodies of influence."""

    gizmoToggled = Signal(bool)
    requestFocusPropeller = Signal()

    def __init__(self, prj: Project, parent=None):
        super().__init__(parent)
        _register_domain_card_help()
        self.prj = prj
        self._editing = False
        self.add(title("Domain and bodies of influence", "The domain scales with the hull; the BOIs decide where the mesh is fine."))
        self.add(hint("Domain sides are multiples of LWL and draft (workshop: ½L ahead, 1L behind, 1.5L wide, 5T deep, 1T air). "
                      "BOIs refine the volume mesh: select one to edit it in 3D or by numbers."))
        y = Card("Symmetry: half or full hull body")
        self.sym_auto = QtWidgets.QRadioButton("Automatic — half for a symmetric upright hull, full otherwise")
        self.sym_half = QtWidgets.QRadioButton("Half body — symmetry midplane at y = 0 (standard run, half the cells)")
        self.sym_full = QtWidgets.QRadioButton("Full body — both sides meshed (heel, drift, asymmetric hull)")
        y.widget_row(self.sym_auto)
        y.widget_row(self.sym_half)
        y.widget_row(self.sym_full)
        self.heel = spin(-30.0, 30.0, 0.5, 2, "°")
        self.drift = spin(-30.0, 30.0, 0.5, 2, "°")
        y.row("Heel (stbd down +) / drift (bow to stbd +)", hbox(self.heel, self.drift, stretch_last=True))
        self.sym_lab = QtWidgets.QLabel("—")
        self.sym_lab.setWordWrap(True)
        y.widget_row(self.sym_lab)
        self.add(y)

        d = Card("Domain extents")
        self.dom_preset = QtWidgets.QComboBox()
        self.dom_preset.addItem("Workshop (0.5L / 1L / 1.5L / 5T)", "workshop")
        self.dom_preset.addItem("ITTC recommended (1.5L / 3L / 2L / 8T)", "ittc")
        self.dom_preset.addItem("Custom ratios", "custom")
        self.dom_preset.currentIndexChanged.connect(self._preset_changed)
        d.row("Domain preset", self.dom_preset)
        self.dom = {}
        for key, label, hi in (
            ("upstream_L", "Upstream of bow [×L]", 10),
            ("downstream_L", "Downstream of stern [×L]", 20),
            ("half_width_L", "Half width [×L]", 10),
            ("depth_T", "Depth below WL [×T]", 50),
            ("air_height_T", "Air above WL [×T]", 20),
        ):
            s = spin(0.05, hi, 0.05, 2)
            s.valueChanged.connect(lambda v, k=key: self._dom_ratio_edited(k, v))
            d.row(label, s)
            self.dom[key] = s
        self.dom_lab = QtWidgets.QLabel("—")
        self.dom_lab.setWordWrap(True)
        d.row("Extents (CFD frame)", self.dom_lab)
        self.add(d)

        b = Card("Bodies of influence")
        self.list = QtWidgets.QListWidget()
        self.list.setMinimumHeight(120)
        b.widget_row(self.list)
        b.widget_row(hbox(button("+ Box", lambda: self.prj.add_boi("box")), button("+ Cylinder", lambda: self.prj.add_boi("cylinder")),
                          button("+ Kelvin wedge", lambda: self.prj.add_boi("wedge")), stretch_last=True))
        b.widget_row(hbox(button("Duplicate", self._dup), button("Remove", self._remove, danger=True),
                          button("Reset to default", lambda: self.prj.reset_bois()), stretch_last=True))
        self.gizmo = QtWidgets.QCheckBox("Move/rotate the selected box with the 3-D gizmo (not the resize box)")
        self.gizmo.toggled.connect(self.gizmoToggled.emit)
        b.widget_row(self.gizmo)
        b.widget_row(caption("Resize a box by dragging its sphere handles, rotate it by dragging a face, translate it with a middle-drag; "
                             "the gizmo moves with its arrows and rotates with its rings."))
        self.add(b)

        e = Card("Selected BOI")
        self.name = QtWidgets.QLineEdit()
        self.enabled = QtWidgets.QCheckBox("enabled (meshed)")
        self.size_mesh = spin(0.01, 1e5, 1.0, 2, "mm")
        self.growth = spin(1.01, 2.0, 0.01, 2)
        e.row("Name", hbox(self.name, self.enabled))
        e.row("Target cell size", self.size_mesh)
        e.row("Growth rate", self.growth)
        self.shape_lab = QtWidgets.QLabel("—")
        e.row("Shape", self.shape_lab)
        self.cx, self.cy, self.cz = (spin(-1e5, 1e5, 0.01, 4, "m") for _ in range(3))
        self.lx, self.ly, self.lz = (spin(1e-4, 1e5, 0.01, 4, "m") for _ in range(3))
        self.yaw = spin(-180, 180, 1.0, 1, "°")
        self.box_rows = [e.form.rowCount()]
        e.row("Centre x / y / z", hbox(self.cx, self.cy, self.cz))
        e.row("Size x / y / z", hbox(self.lx, self.ly, self.lz))
        e.row("Yaw about z", self.yaw)
        self.radius = spin(1e-4, 1e5, 0.01, 4, "m")
        self.height = spin(1e-4, 1e5, 0.01, 4, "m")
        self.axis = QtWidgets.QComboBox()
        self.axis.addItems(["x", "y", "z"])
        e.row("Radius / height / axis", hbox(self.radius, self.height, self.axis))
        self.ax_, self.ay_ = spin(-1e5, 1e5, 0.01, 4, "m"), spin(-1e5, 1e5, 0.01, 4, "m")
        self.half_angle = spin(1.0, 89.0, 0.5, 2, "°")
        self.length = spin(1e-4, 1e5, 0.01, 4, "m")
        self.z0, self.z1 = spin(-1e5, 1e5, 0.01, 4, "m"), spin(-1e5, 1e5, 0.01, 4, "m")
        e.row("Apex x / y", hbox(self.ax_, self.ay_))
        e.row("Half angle / length", hbox(self.half_angle, self.length))
        e.row("z bottom / top", hbox(self.z0, self.z1))
        self.vol_lab = QtWidgets.QLabel("—")
        e.row("Volume / est. cells", self.vol_lab)
        self.add(e)

        pr = Card("Propeller plane (nominal wake)")
        self.sp_mode_combo = QtWidgets.QComboBox()
        for label, key in SP_MODE_CHOICES:
            self.sp_mode_combo.addItem(label, key)
        self.sp_mode_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.sp_mode_combo.setMinimumContentsLength(22)
        pr.row("Self-propulsion mode", self.sp_mode_combo)
        self.use_synth_btn = button(
            "Load synthesized 3D blade from run",
            self._load_synthesized_blade_into_vof,
            tip="Inject the synthesized 3D blade's open-water K_T/K_Q curve and custom radial loading G(r) from <work_dir>/blade_design into Hull VOF self-propulsion",
        )
        pr.widget_row(flow(self.use_synth_btn))
        self.synth_status_lab = caption("Self-propulsion source: towed bare hull.")
        pr.widget_row(self.synth_status_lab)
        self.prop_on = QtWidgets.QCheckBox("extract the nominal wake 1 − u/V on a propeller disk (post stage)")
        pr.widget_row(self.prop_on)
        self.prop_arr = QtWidgets.QComboBox()
        self.prop_arr.addItems(PROP_ARRANGEMENTS)
        self.prop_arr.setToolTip("One propeller on the centre line, or two mirrored about it (twin screws). With two, the editor "
                                 "below is the starboard disk; the port disk is its mirror image, drawn in the 3-D view.")
        pr.row("Propellers", self.prop_arr)
        self.prop_x = spin(-1e4, 1e4, 0.01, 4, "m")
        self.prop_xl = spin(0.0, 1.5, 0.005, 4)
        pr.row("x behind midship / x/L from the bow", hbox(self.prop_x, self.prop_xl))
        self.prop_y = spin(-1e4, 1e4, 0.01, 4, "m")
        self.prop_z = spin(-1e4, 1e4, 0.005, 4, "m")
        pr.row("Centre y (starboard; 0 single screw) / z (below WL −)", hbox(self.prop_y, self.prop_z))
        self.prop_d = spin(1e-4, 1e3, 0.005, 4, "m")
        self.prop_hub = spin(0.0, 0.9, 0.01, 3)
        pr.row("Diameter / hub ratio", hbox(self.prop_d, self.prop_hub))
        self.prop_nr = ispin(3, 60)
        self.prop_nt = ispin(12, 360, 12)
        pr.row("Polar grid radial × circumferential", hbox(self.prop_nr, self.prop_nt))
        self.prop_lab = QtWidgets.QLabel("—")
        self.prop_lab.setWordWrap(True)
        pr.widget_row(self.prop_lab)
        pr.widget_row(hbox(button("Show in the 3-D view", self.requestFocusPropeller.emit, tip="Zoom the 3-D view on the propeller plane (the amber disk)"),
                           button("Reset to auto", self._reset_propeller_auto, tip="Clear manual coordinates and place the disk automatically from the stern"),
                           stretch_last=True))
        pr.widget_row(caption("The disk is drawn in amber in the 3-D view while this page is open; 'Show in the 3-D view' (or Propeller in the action bar, "
                              "on any page) zooms on it and shows its name and diameter. The post stage creates a yz plane at this x in Fluent, reads the "
                              "axial velocity and integrates the wake fraction over the disk (half models are mirrored)."))
        self.add(pr)
        self.finish()
        self.editor = e

        self.sym_auto.toggled.connect(lambda v: self.prj.set_symmetry("auto") if v else None)
        self.sym_half.toggled.connect(lambda v: self.prj.set_symmetry("half") if v else None)
        self.sym_full.toggled.connect(lambda v: self.prj.set_symmetry("full") if v else None)
        self.heel.valueChanged.connect(lambda _v: self.prj.set_heel_drift(self.heel.value(), self.drift.value()))
        self.drift.valueChanged.connect(lambda _v: self.prj.set_heel_drift(self.heel.value(), self.drift.value()))
        self.sp_mode_combo.currentIndexChanged.connect(self._on_sp_mode_changed)
        self.prop_on.toggled.connect(lambda v: self.prj.set_propeller(enabled=bool(v)))
        self.prop_arr.currentIndexChanged.connect(lambda i: self.prj.set_propeller(arrangement="twin" if i == 1 else "single"))
        self.prop_x.valueChanged.connect(lambda v: self.prj.set_propeller(x=float(v)))
        self.prop_xl.valueChanged.connect(lambda v: self.prj.set_propeller(x=float(-0.5 * self.prj.L + v * self.prj.L)))
        self.prop_y.valueChanged.connect(lambda v: self.prj.set_propeller(y=float(v)))
        self.prop_z.valueChanged.connect(lambda v: self.prj.set_propeller(z=float(v)))
        self.prop_d.valueChanged.connect(lambda v: self.prj.set_propeller(diameter=float(v), hub_diameter=float(v) * self.prop_hub.value()))
        self.prop_hub.valueChanged.connect(lambda v: self.prj.set_propeller(hub_ratio=float(v), hub_diameter=self.prop_d.value() * float(v)))
        self.prop_nr.valueChanged.connect(lambda v: self.prj.set_propeller(n_radial=int(v)))
        self.prop_nt.valueChanged.connect(lambda v: self.prj.set_propeller(n_circ=int(v)))

        self.list.currentItemChanged.connect(self._select)
        self.list.itemChanged.connect(self._enabled_toggled)
        self.name.editingFinished.connect(self._rename)
        self.enabled.toggled.connect(lambda v: self._set("enabled", bool(v)))
        self.size_mesh.valueChanged.connect(lambda v: self._set("size_mesh", v / 1000.0))
        self.growth.valueChanged.connect(lambda v: self._set("growth_rate", v))
        for w, key, idx in (
            (self.cx, "center", 0), (self.cy, "center", 1), (self.cz, "center", 2),
            (self.lx, "size", 0), (self.ly, "size", 1), (self.lz, "size", 2),
            (self.ax_, "apex", 0), (self.ay_, "apex", 1), (self.z0, "z_range", 0), (self.z1, "z_range", 1),
        ):
            w.valueChanged.connect(lambda v, k=key, i=idx: self._set_idx(k, i, v))
        self.yaw.valueChanged.connect(lambda v: self._set("yaw_deg", v))
        self.radius.valueChanged.connect(lambda v: self._set("radius", v))
        self.height.valueChanged.connect(lambda v: self._set("height", v))
        self.axis.currentTextChanged.connect(lambda v: self._set("axis", v))
        self.half_angle.valueChanged.connect(lambda v: self._set("half_angle_deg", v))
        self.length.valueChanged.connect(lambda v: self._set("length", v))
        prj.changed.connect(self.refresh)
        self.refresh("domain")
        self.refresh("bois")
        self._sync_sp_mode_widgets()

    def _current(self):
        return self.prj.get_boi(self.prj.boi_selected) if self.prj.boi_selected else None

    def _set(self, key, value):
        b = self._current()
        if b is None or self._editing:
            return
        setattr(b, key, value)
        self.prj.touch("bois")

    def _set_idx(self, key, idx, value):
        b = self._current()
        if b is None or self._editing:
            return
        vals = list(getattr(b, key))
        vals[idx] = float(value)
        setattr(b, key, vals)
        self.prj.touch("bois")

    def _rename(self):
        b = self._current()
        if b and self.name.text() != b.name:
            self.prj.rename_boi(b.name, self.name.text())

    def _select(self, cur, prev):
        if cur is None or self._editing:
            return
        name = cur.data(Qt.UserRole)
        if name != self.prj.boi_selected:
            self.prj.boi_selected = name
            self.prj.changed.emit("bois")

    def _enabled_toggled(self, item):
        if self._editing:
            return
        b = self.prj.get_boi(item.data(Qt.UserRole))
        if b is not None:
            b.enabled = item.checkState() == Qt.Checked
            self.prj.touch("bois")

    def _dup(self):
        if self.prj.boi_selected:
            self.prj.duplicate_boi(self.prj.boi_selected)

    def _remove(self):
        if self.prj.boi_selected:
            self.prj.remove_boi(self.prj.boi_selected)

    def _preset_changed(self, _i: int):
        key = self.dom_preset.currentData()
        if key in DOMAIN_PRESETS:
            self.prj.cfg["domain"]["preset"] = key
            for k, val in DOMAIN_PRESETS[key].items():
                self.prj.cfg["domain"][k] = float(val)
            self.prj.touch("domain")
        elif key == "custom":
            self.prj.cfg["domain"]["preset"] = "custom"
            self.prj.touch("domain")

    def _dom_ratio_edited(self, key: str, value: float):
        self.prj.cfg["domain"][key] = float(value)
        matched = "custom"
        for pkey, vals in DOMAIN_PRESETS.items():
            if all(abs(float(self.prj.cfg["domain"].get(k, 0.0)) - pv) < 1e-6 for k, pv in vals.items()):
                matched = pkey
                break
        self.prj.cfg["domain"]["preset"] = matched
        self.prj.touch("domain")

    def _reset_propeller_auto(self):
        pc = self.prj.propeller_cfg()
        for k in ("x", "z", "diameter", "hub_diameter"):
            pc[k] = None
        pc["placement"] = "auto"
        self.prj.touch("propeller")

    def _on_sp_mode_changed(self, _i: int = 0) -> None:
        mode = str(self.sp_mode_combo.currentData() or "none")
        pc = self.prj.propeller_cfg()
        pw = self.prj.cfg.setdefault("powering", {})
        ow = pc.setdefault("open_water", {})
        if mode == "none":
            pc["model"] = "none"
        else:
            pc["model"] = "disk"
            pc["enabled"] = True
            pw["propeller_update"] = mode
            if mode == "synthesized_blade":
                ow["source"] = "synthesized_blade"
            elif mode == "given" and ow.get("source") == "synthesized_blade":
                ow["source"] = "table" if ow.get("table") else ("file" if ow.get("file") else "bseries")
        self.prj.touch("propeller")

    def _resolve_blade_result_path(self) -> Path:
        raw_wd = str(self.prj.cfg.get("work_dir") or "").strip()
        if raw_wd:
            cand = Path(raw_wd)
            if cand.is_absolute() or (cand / "blade_design" / "propeller_design_result.json").is_file():
                return cand / "blade_design" / "propeller_design_result.json"
            return (self.prj.base_dir / cand) / "blade_design" / "propeller_design_result.json"
        return self.prj.base_dir / "runs" / self.prj.project_name / "blade_design" / "propeller_design_result.json"

    def _load_synthesized_blade_into_vof(self) -> Optional[Dict[str, Any]]:
        res_path = self._resolve_blade_result_path()
        if not res_path.is_file():
            msg = f"Synthesized blade file not found at {res_path} — run Blade design first."
            self.synth_status_lab.setText(msg)
            self.prj.message.emit(msg)
            return None
        try:
            if pr_mod is not None and hasattr(pr_mod, "inject_synthesized_blade_into_cfg"):
                summary = pr_mod.inject_synthesized_blade_into_cfg(
                    self.prj.cfg, res_path, enable_self_propulsion=True
                )
            else:
                summary = _fallback_inject_synthesized_blade_into_cfg(
                    self.prj.cfg, res_path, enable_self_propulsion=True
                )
        except Exception as exc:
            msg = f"Failed to load synthesized 3D blade: {exc}"
            self.synth_status_lab.setText(msg)
            self.prj.message.emit(msg)
            return None

        pc = self.prj.propeller_cfg()
        ow = pc.setdefault("open_water", {})
        summ = summary if isinstance(summary, dict) else (ow.get("synthesized_summary") or {})
        if isinstance(summ, dict) and "synthesized_summary" not in ow:
            ow["synthesized_summary"] = summ

        hr = summ.get("hub_ratio") if isinstance(summ, dict) else None
        if hr is not None:
            pc["hub_ratio"] = float(hr)
            set_silent(self.prop_hub, float(hr))

        d_mod = None
        if isinstance(summ, dict):
            if summ.get("D_model_m") is not None:
                d_mod = float(summ["D_model_m"])
            elif summ.get("D_model") is not None:
                d_mod = float(summ["D_model"])
            elif summ.get("D_m") is not None or summ.get("D") is not None:
                d_raw = float(summ["D_m"] if summ.get("D_m") is not None else summ["D"])
                lam = max(float((self.prj.cfg.get("hull") or {}).get("scale_ratio") or 1.0), 1.0)
                d_mod = d_raw / lam if lam > 1.0 + 1e-9 else d_raw
        if d_mod is not None and d_mod > 0:
            if pc.get("placement") == "absolute" or pc.get("diameter") is not None:
                pc["diameter"] = d_mod
                pc["hub_diameter"] = d_mod * float(pc.get("hub_ratio") or 0.18)
            set_silent(self.prop_d, d_mod)

        self.prj.touch("propeller")
        txt = f"Synthesized 3D blade loaded: {_format_synth_blade_summary(summ if isinstance(summ, dict) else {})}"
        self.synth_status_lab.setText(txt)
        self.prj.message.emit(txt)
        return summ if isinstance(summ, dict) else {}

    def _sync_sp_mode_widgets(self) -> None:
        pc = self.prj.propeller_cfg()
        model = str(pc.get("model") or "none").strip().lower()
        pw = self.prj.cfg.get("powering") or {}
        ow = pc.get("open_water") or {}
        upd = str(pw.get("propeller_update") or "after_bare_hull").strip().lower()
        ow_src = str(ow.get("source") or "bseries").strip().lower()

        if model != "disk":
            mode_key = "none"
        elif upd == "synthesized_blade" or ow_src == "synthesized_blade":
            mode_key = "synthesized_blade"
        elif upd == "given":
            mode_key = "given"
        else:
            mode_key = "after_bare_hull"

        _set_combo_data_silent(self.sp_mode_combo, mode_key)
        summ = ow.get("synthesized_summary")
        has_summ = isinstance(summ, dict) and bool(summ)
        if mode_key == "none":
            if has_summ:
                self.synth_status_lab.setText(f"Self-propulsion source: towed bare hull (cached blade: {_format_synth_blade_summary(summ)}).")
            else:
                self.synth_status_lab.setText("Self-propulsion source: towed bare hull.")
        elif mode_key == "synthesized_blade":
            if has_summ:
                self.synth_status_lab.setText(f"Synthesized 3D blade active: {_format_synth_blade_summary(summ)}")
            else:
                self.synth_status_lab.setText("Synthesized 3D blade selected — click 'Load synthesized 3D blade from run' after Blade design.")
        elif mode_key == "after_bare_hull":
            self.synth_status_lab.setText("Self-propulsion source: working disk auto-redesigned after bare hull (B-series).")
        else:
            self.synth_status_lab.setText(f"Self-propulsion source: working disk with configured open-water curve ({ow_src}).")

    def refresh(self, what: str = ""):
        if what in ("domain", "waterline", "hull", "config", ""):
            for k, s in self.dom.items():
                set_silent(s, float(self.prj.cfg["domain"][k]))
            preset = str(self.prj.cfg["domain"].get("preset") or "")
            if preset not in ("workshop", "ittc", "custom"):
                preset = "custom"
                for pkey, vals in DOMAIN_PRESETS.items():
                    if all(abs(float(self.prj.cfg["domain"].get(k, 0.0)) - pv) < 1e-6 for k, pv in vals.items()):
                        preset = pkey
                        break
            self.dom_preset.blockSignals(True)
            self.dom_preset.setCurrentIndex(max(0, self.dom_preset.findData(preset)))
            self.dom_preset.blockSignals(False)
            raw_sym = str(self.prj.cfg["domain"].get("symmetry", "half")).lower()
            is_auto = raw_sym.startswith("auto")
            is_full_choice = raw_sym.startswith("full")
            set_silent(self.sym_auto, is_auto)
            set_silent(self.sym_half, not is_auto and not is_full_choice)
            set_silent(self.sym_full, is_full_choice)
            full = self.prj.full_domain
            set_silent(self.heel, self.prj.heel_deg)
            set_silent(self.drift, self.prj.drift_deg)
            self.heel.setEnabled(full or is_auto)
            self.drift.setEnabled(full or is_auto)
            sym = self.prj.symmetry
            self.sym_lab.setText((f"input: {sym.get('kind', '?')} hull" + (f" on {sym['side']}" if sym.get("side") else "") + " · ")
                                 + ("full domain: a half hull is mirrored in the geometry stage; the forces are the whole ship; no midplane band."
                                    if full else "half domain: a full hull is split on the centre plane; Fluent forces are doubled in the post stage."))
            if self.prj.full is not None:
                d = self.prj.domain_cfd()
                self.dom_lab.setText(f"x {d['x_in']:.3g} … {d['x_out']:.3g} m · y {d['y_min']:.3g} … {d['y_max']:.3g} m · z {d['z_bottom']:.3g} … {d['z_top']:.3g} m")
        if what in ("propeller", "waterline", "hull", "config", "speed", "project", ""):
            self._sync_sp_mode_widgets()
            if self.isVisible():
                self._refresh_propeller()
            else:
                self._prop_stale = True
        if what in ("bois", "bois-values", "hull", "config", ""):
            self._editing = True
            try:
                if what != "bois-values":
                    self.list.clear()
                    for b in self.prj.bois:
                        it = QtWidgets.QListWidgetItem(f"{b.name}   ·   {b.shape}   ·   {b.size_mesh*1000:.3g} mm")
                        it.setData(Qt.UserRole, b.name)
                        it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                        it.setCheckState(Qt.Checked if b.enabled else Qt.Unchecked)
                        self.list.addItem(it)
                        if b.name == self.prj.boi_selected:
                            self.list.setCurrentItem(it)
                b = self._current()
                self.editor.setEnabled(b is not None)
                if b is not None:
                    self.name.setText(b.name)
                    set_silent(self.enabled, b.enabled)
                    set_silent(self.size_mesh, b.size_mesh * 1000.0)
                    set_silent(self.growth, b.growth_rate)
                    self.shape_lab.setText(b.shape)
                    for w, v in (
                        (self.cx, b.center[0]), (self.cy, b.center[1]), (self.cz, b.center[2]),
                        (self.lx, b.size[0]), (self.ly, b.size[1]), (self.lz, b.size[2]),
                        (self.yaw, b.yaw_deg), (self.radius, b.radius), (self.height, b.height),
                        (self.ax_, b.apex[0]), (self.ay_, b.apex[1]), (self.half_angle, b.half_angle_deg),
                        (self.length, b.length), (self.z0, b.z_range[0]), (self.z1, b.z_range[1]),
                    ):
                        set_silent(w, v)
                    set_silent(self.axis, b.axis)
                    is_box, is_cyl, is_wedge = b.shape == "box", b.shape == "cylinder", b.shape == "wedge"
                    for w in (self.cx, self.cy, self.cz):
                        w.setEnabled(is_box or is_cyl)
                    for w in (self.lx, self.ly, self.lz):
                        w.setEnabled(is_box)
                    self.yaw.setEnabled(is_box or is_wedge)
                    for w in (self.radius, self.height, self.axis):
                        w.setEnabled(is_cyl)
                    for w in (self.ax_, self.ay_, self.half_angle, self.length, self.z0, self.z1):
                        w.setEnabled(is_wedge)
                    vol = b.volume()
                    cells = vol / max(b.size_mesh, 1e-9) ** 3
                    self.vol_lab.setText(f"{vol:.4g} m³ · ~{cells:.2e} cells at {b.size_mesh*1000:.3g} mm"
                                         + ("" if self.prj.full_domain else f" (half domain ≈ {cells/2:.2e})"))
            finally:
                self._editing = False

    def refresh_propeller_if_stale(self) -> None:
        if getattr(self, "_prop_stale", False):
            self._prop_stale = False
            self._refresh_propeller()

    def _refresh_propeller(self):
        p = self.prj.propeller_cfg()
        on = bool(p.get("enabled", False))
        set_silent(self.prop_on, on)
        from hullres.arrangement import kind as _kind

        twin = _kind(p) == "twin"
        set_silent(self.prop_arr, PROP_ARRANGEMENTS[1 if twin else 0])
        for w in (self.prop_arr, self.prop_x, self.prop_xl, self.prop_y, self.prop_z, self.prop_d, self.prop_hub, self.prop_nr, self.prop_nt):
            w.setEnabled(on)
        arr = self.prj.propeller_arrangement() if self.prj.full is not None else None
        disk = self.prj.propeller_disk() if self.prj.full is not None else None
        if disk is None:
            self.prop_lab.setText("off" if not on else "load a hull to place the disk")
            return
        L = self.prj.L
        set_silent(self.prop_x, disk.x)
        set_silent(self.prop_xl, (disk.x + 0.5 * L) / L if L > 0 else 0.0)
        set_silent(self.prop_y, disk.y)
        set_silent(self.prop_z, disk.z)
        set_silent(self.prop_d, disk.diameter)
        set_silent(self.prop_hub, disk.hub_diameter / disk.diameter if disk.diameter > 0 else 0.0)
        set_silent(self.prop_nr, disk.n_radial)
        set_silent(self.prop_nt, disk.n_circ)
        top = disk.z + disk.radius
        x_stern = (self.prj.hyd.x_stern - self.prj.x_mid) if self.prj.hyd else 0.5 * L
        twin_txt = ""
        if arr is not None and arr.n_propellers >= 2:
            port = min(arr.disks, key=lambda q: q.y)
            stbd = max(arr.disks, key=lambda q: q.y)
            twin_txt = f" · twin screws: the port disk is the mirror image at y {port.y:+.4g} m ({port.hand}-handed; starboard {stbd.hand}-handed)"
            if (arr.room or {}).get("no_room_under_hull"):
                twin_txt += " · no room under this stern: the pair is behind the hull (a fine stern suits a single screw)"
        self.prop_lab.setText(f"disk area {disk.area:.4g} m² · top of the disk {(-top)*1e3:.0f} mm below the still waterline · "
                              f"{(x_stern - disk.x) / L * 100:.1f} % L ahead of the stern"
                              + ("" if top < 0 else " · the disk crosses the free surface") + twin_txt)
        self.prop_lab.setObjectName("err" if top >= 0 else "hint")
        self.prop_lab.style().unpolish(self.prop_lab)
        self.prop_lab.style().polish(self.prop_lab)
