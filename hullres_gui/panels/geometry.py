"""Geometry set-up page: hull file loading, axis orientation, unit scales and detected hull features."""

from __future__ import annotations

from qtpy import QtWidgets
from qtpy.QtCore import Signal

from .. import theme
from ..state import Project
from ..widgets import Card, KeyValueTable, ScrollPanel, breakable, button, caption, hbox, hint, set_silent, spin, title

AXES = ["+x", "-x", "+y", "-y", "+z", "-z"]


class GeometryPanel(ScrollPanel):
    requestOpen = Signal()
    requestView = Signal(str)

    def __init__(self, prj: Project, parent=None):
        super().__init__(parent)
        self.prj = prj
        self.add(title("Hull geometry", "Load the hull and confirm which way it points; nothing else is changed."))
        self.add(hint("Load the hull as a STEP solid (faces stay pickable) or a closed STL. The hull is re-oriented so the bow "
                      "faces the inflow (-x) and z is up; nothing else is changed."))
        c = Card("Hull file")
        self.path_lab = QtWidgets.QLabel("—")
        self.path_lab.setWordWrap(True)
        c.widget_row(hbox(button("Open hull…", self.requestOpen.emit, primary=True), button("Reload", self._reload), stretch_last=True))
        c.row("File", self.path_lab)
        self.info_lab = QtWidgets.QLabel("—")
        self.info_lab.setWordWrap(True)
        c.row("Loaded", self.info_lab)
        self.add(c)

        o = Card("Orientation and units")
        self.len_axis = QtWidgets.QComboBox()
        self.len_axis.addItems(AXES)
        self.up_axis = QtWidgets.QComboBox()
        self.up_axis.addItems(AXES)
        self.units = spin(1e-6, 1e6, 0.001, 6)
        self.cad_units = spin(1e-6, 1e6, 0.001, 6)
        o.row("Stern → bow axis", self.len_axis)
        o.row("Up axis", self.up_axis)
        o.row("Mesh units → m", self.units)
        o.row("CAD units factor", self.cad_units)
        o.widget_row(caption("STL/OBJ files carry no unit: 0.001 for a hull drawn in mm. STEP/IGES carry their own unit, keep 1.0."))
        o.widget_row(hbox(button("Turn hull around (bow ↔ stern)", self._flip, tip="Same as picking the opposite end face as the inflow"), stretch_last=True))
        self.add(o)

        d = Card("Dimensions (as loaded)")
        self.dims = KeyValueTable()
        self.dims.setMinimumHeight(170)
        d.widget_row(self.dims)
        self.add(d)

        f = Card("What the program found on this hull")
        self.found = KeyValueTable()
        self.found.setMinimumHeight(200)
        f.widget_row(self.found)
        self.found_warn = QtWidgets.QLabel("")
        self.found_warn.setWordWrap(True)
        self.found_warn.setStyleSheet(f"color: {theme.C['amber_700']}; font-weight: 600;")
        f.widget_row(self.found_warn)
        f.widget_row(caption("Measured at the current waterline in the CFD frame (bow at −x, midship x = 0, still water z = 0). The mesh "
                             "sizes, the bodies of influence, the propeller disk, the domain and the views on the geometry are derived "
                             "from these: a transom, a bulb, a flat bottom or a full-scale ship are handled without editing anything."))
        self.add(f)
        self.finish()

        self.len_axis.currentTextChanged.connect(lambda v: self._set_axis("length_axis", v))
        self.up_axis.currentTextChanged.connect(lambda v: self._set_axis("up_axis", v))
        self.units.valueChanged.connect(lambda v: self._set_cfg("units_scale", v))
        self.cad_units.valueChanged.connect(lambda v: self._set_cfg("cad_units_scale", v))
        prj.changed.connect(self.refresh)
        self.refresh("hull")

    def _set_axis(self, key, value):
        self.prj.cfg["hull"][key] = value
        self._reload()

    def _set_cfg(self, key, value):
        old = float(self.prj.cfg["hull"].get(key, 1.0) or 1.0)
        if abs(old - float(value)) < 1e-15:
            return
        self.prj.cfg["hull"][key] = float(value)
        self.prj.dirty = True
        self._reload()

    def _reload(self):
        if self.prj.hull is not None:
            try:
                self.prj.load_hull(self.prj.hull.path)
            except Exception as exc:
                self.prj.message.emit(f"reload failed: {exc}")

    def _flip(self):
        self.prj.flip_length_axis()

    def refresh(self, what: str = ""):
        if what in ("waterline", "speed"):
            self._refresh_found(place=False)
            return
        if what not in ("hull", "config", ""):
            return
        h = self.prj.cfg["hull"]
        set_silent(self.len_axis, h.get("length_axis", "+x"))
        set_silent(self.up_axis, h.get("up_axis", "+z"))
        set_silent(self.units, float(h.get("units_scale", 1.0)))
        set_silent(self.cad_units, float(h.get("cad_units_scale", 1.0)))
        hull = self.prj.hull
        if hull is None:
            self.path_lab.setText(breakable(h.get("file") or "—"))
            self.info_lab.setText("no hull loaded")
            self.dims.set_rows([])
            self.found.set_rows([])
            self.found_warn.setText("")
            return
        self.path_lab.setText(breakable(hull.path))
        self.info_lab.setText(f"{hull.kind} · {hull.n_faces} pickable face(s) · " + "; ".join(hull.notes))
        b = self.prj.full.bounds
        sym = self.prj.symmetry
        self.dims.set_rows([
            ("Length overall [m]", float(b[1, 0] - b[0, 0])),
            ("Beam overall [m]", float(b[1, 1] - b[0, 1])),
            ("Height keel→deck [m]", float(b[1, 2] - b[0, 2])),
            ("Input", f"{sym['kind']} hull" + (f" on {sym['side']}" if sym["side"] else "")),
            ("Watertight (full)", str(self.prj.full.is_watertight)),
            ("Triangles (full)", int(len(self.prj.full.faces))),
        ])
        self._refresh_found()

    def _refresh_found(self, place: bool = True) -> None:
        from hullres import units

        f = self.prj.features() if self.prj.hull is not None else None
        if not f:
            self.found.set_rows([])
            self.found_warn.setText("")
            return
        L = f["LWL"]
        tr, bulb = f.get("transom") or {}, f.get("bulb") or {}
        rows = [
            ("Stern", "transom stern" if tr.get("present") else "pointed (no transom)"),
            ("Waterline length L_WL / overall", f"{units.length(L, 4, L)} / {units.length(f['LOA'], 4, L)}"),
            ("Beam B / draught T (midship, deepest)", f"{units.length(f['B'], 4, L)} / {units.length(f['T_mid'], 4, L)}, {units.length(f['T_max'], 4, L)}"),
        ]
        if tr.get("present"):
            rows.append(("Transom", (f"immersed {units.length(tr['immersion'], 3, L)}, {units.length(tr['breadth'], 3, L)} wide, "
                                     f"{tr['area_immersed']:.3g} m² under water" if tr.get("immersed") else "dry at rest (above the waterline)")
                         + (f"; Fn_T {tr['Fn_T']:.2f}: {tr['regime']}" if tr.get("Fn_T") else "")))
        rows.append(("Bulbous bow", (f"yes: {bulb['area']:.3g} m² at the FP, tip {units.length(bulb['protrusion'], 3, L)} ahead" if bulb.get("present") else "no")))
        rows.append(("Flat bottom", f"{100 * f['flat_bottom_fraction']:.0f} % of the wetted surface faces straight down"))
        pb = f.get("parallel_body")
        rows.append(("Parallel middle body", f"x {pb[0]:+.3g} … {pb[1]:+.3g} m ({100 * (pb[1] - pb[0]) / L:.0f} % of L)" if pb else "none"))
        if f.get("Re"):
            rows.append(("Scale", f"{f['scale']} scale: Re {f['Re']:.3g}, Fn {f['Fn']:.3g}, transverse wavelength {units.length(f['wavelength_max'], 3, L)}"))
        if self.prj.propeller_cfg().get("enabled", False):
            ds = self.prj.propeller_disks(compute=place)
            if not ds and not place:
                rows.append(("Propeller disk", "placed from the stern (auto) when the Domain & BOI page opens, or with the Propeller button"))
            if ds:
                d = ds[0]
                how = "placed from the stern (auto)" if self.prj.propeller_auto() else "from the propeller settings"
                twin = f", twin screws at y ±{abs(d.y):.3g} m" if len(ds) >= 2 else ""
                rows.append(("Propeller disk", f"x {d.x:+.3g} m, z {d.z:+.3g} m, D {units.length(d.diameter, 3, L)}{twin}: {how}"))
        self.found.set_rows(rows)
        warn = []
        if f.get("bow_direction_suspect"):
            warn.append("The flat end face is at the bow: the hull may point the wrong way. Use 'Turn hull around' if the transom is at the front.")
        if abs(f.get("y_centre", 0.0)) > 0.01 * max(f["B"], 1e-9) and not self.prj.symmetry.get("kind") == "half":
            warn.append(f"The hull's centre plane is {units.length(f['y_centre'], 3, L)} off y = 0: check the hull file's origin.")
        self.found_warn.setText("\n".join(warn))
