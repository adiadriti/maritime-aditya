"""Boundaries set-up page: domain boundary types and hull face grouping."""

from __future__ import annotations

from qtpy import QtWidgets
from qtpy.QtCore import Qt, Signal

from hullres import boundaries as bnd

from ..state import Project
from ..widgets import Card, ScrollPanel, button, hbox, hint, set_silent, title


class BoundariesPanel(ScrollPanel):
    requestSelect = Signal(str, object)     # ('domain', side) / ('hull', index): highlight in 3D
    pickModeChanged = Signal(bool)

    def __init__(self, prj: Project, parent=None):
        super().__init__(parent)
        self.prj = prj
        self._current = None
        self.add(title("Boundaries", "Every face gets a name and a Fluent type before meshing starts — by itself; you check it."))
        self.add(hint("The faces of the water block get their Fluent type by themselves (inflow, outflow, symmetry …). The faces of a hull you "
                      "load are assigned from their place and direction: transom, deck, and the hull surface. Check them in the list or in the 3-D "
                      "view (each group has its own colour; click a face, click again for the face behind) and change any face below."))
        s = Card("Selected face")
        self.sel_lab = QtWidgets.QLabel("nothing selected")
        self.sel_lab.setWordWrap(True)
        s.widget_row(self.sel_lab)
        self.type_combo = QtWidgets.QComboBox()
        s.row("Fluent type", self.type_combo)
        self.inflow_btn = button("Make this end face the inflow", self._make_inflow, tip="Turns the hull around if you picked the x_max face")
        s.widget_row(self.inflow_btn)
        self.group_combo = QtWidgets.QComboBox()
        self.group_combo.setEditable(True)
        self.group_combo.addItems(["ship", "transom", "deck", "bulb", "skeg", "appendage"])
        s.row("Hull face group", hbox(self.group_combo, button("Apply", self._apply_group)))
        self.add(s)

        f = Card("All faces")
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Face", "Role / group", "Type", "Area [m²]", "Found from the shape"])
        self.tree.setMinimumHeight(260)
        self.tree.setAlternatingRowColors(True)
        self.tree.header().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        for col in (1, 2, 3, 4):
            self.tree.header().setSectionResizeMode(col, QtWidgets.QHeaderView.ResizeToContents)
        self.tree.header().setStretchLastSection(False)
        f.widget_row(self.tree)
        f.widget_row(hbox(button("Auto-assign hull faces", self._auto_assign, primary=True,
                                 tip="Assign every hull face again from its place and direction: transom, deck, hull surface"),
                          button("Clear hull groups", self._clear_groups), button("Reset types", self._reset_types), stretch_last=True))
        self.add(f)
        self.summary = QtWidgets.QLabel("")
        self.summary.setObjectName("hint")
        self.summary.setWordWrap(True)
        self.add(self.summary)
        self.finish()

        self.type_combo.currentTextChanged.connect(self._type_changed)
        self.tree.itemClicked.connect(self._tree_clicked)
        prj.changed.connect(self.refresh)
        self.refresh("boundaries")

    def show_entity(self, ent) -> None:
        """Called by the main window when the viewport picked something."""
        self._current = ent
        if ent is None:
            self.sel_lab.setText("nothing selected (click a face)")
            self.type_combo.setEnabled(False)
            self.inflow_btn.setEnabled(False)
            self.group_combo.setEnabled(False)
            return
        types = self.prj.boundary_types()
        if ent.kind == "domain":
            role = self.prj.side_names()[ent.key]
            self.sel_lab.setText(f"Domain face <b>{role}</b> ({ent.key}) · {ent.area:.4g} m²")
            self.type_combo.blockSignals(True)
            self.type_combo.clear()
            self.type_combo.addItems(bnd.TYPE_CHOICES.get(role, bnd.ALLOWED_TYPES))
            set_silent(self.type_combo, types.get(role, ""))
            self.type_combo.blockSignals(False)
            self.type_combo.setEnabled(True)
            self.inflow_btn.setEnabled(ent.key in ("x_min", "x_max"))
            self.group_combo.setEnabled(False)
        else:
            g = self.prj.face_group(ent.key)
            self.sel_lab.setText(f"Hull face <b>{ent.name}</b> · {ent.area:.4g} m² · group <b>{g}</b> → {types.get('ship', 'wall')}")
            self.type_combo.setEnabled(False)
            self.inflow_btn.setEnabled(False)
            self.group_combo.setEnabled(True)
            set_silent(self.group_combo, g)

    def _type_changed(self, typ: str):
        if self._current is not None and self._current.kind == "domain" and typ:
            self.prj.set_boundary_type(self.prj.side_names()[self._current.key], typ)

    def _make_inflow(self):
        if self._current is None or self._current.kind != "domain":
            return
        if self._current.key == "x_min":
            self.prj.message.emit("that face is already the inflow")
        elif self._current.key == "x_max":
            self.prj.flip_length_axis()
        else:
            self.prj.message.emit("the inflow must be an end face (perpendicular to the ship length)")

    def _apply_group(self):
        if self._current is not None and self._current.kind == "hull":
            self.prj.set_face_group(self._current.key, self.group_combo.currentText())
            self.show_entity(self._current)

    def _auto_assign(self):
        if self.prj.hull is None:
            self.prj.message.emit("load a hull first")
            return
        if not isinstance(self.prj.cfg.get("boundaries"), dict):
            self.prj.cfg["boundaries"] = {}
        self.prj.cfg["boundaries"]["auto_groups"] = True
        self.prj.auto_assign_faces()

    def _clear_groups(self):
        self.prj.hull_groups = {}
        if isinstance(self.prj.cfg.get("boundaries"), dict):
            self.prj.cfg["boundaries"]["auto_groups"] = False
        self.prj.touch("boundaries")

    def _reset_types(self):
        if isinstance(self.prj.cfg.get("boundaries"), dict):
            self.prj.cfg["boundaries"]["types"] = {}
        self.prj.touch("boundaries")

    def _tree_clicked(self, item, col):
        data = item.data(0, Qt.UserRole)
        if data:
            self.requestSelect.emit(data[0], data[1])

    def refresh(self, what: str = ""):
        if what not in ("boundaries", "hull", "config", "domain", ""):
            return
        types = self.prj.boundary_types()
        self.tree.clear()
        dom = QtWidgets.QTreeWidgetItem(["Domain faces", "", "", ""])
        self.tree.addTopLevelItem(dom)
        dm = self.prj.domain_model() if self.prj.full is not None else None
        names = self.prj.side_names()
        for side in bnd.DOMAIN_SIDES:
            role = names[side]
            area = ""
            if dm:
                dx, dy, dz = dm["x_max"] - dm["x_min"], dm["y_max"] - dm["y_min"], dm["z_max"] - dm["z_min"]
                area = f"{ {'x': dy*dz, 'y': dx*dz, 'z': dx*dy}[side[0]]:.4g}"
            it = QtWidgets.QTreeWidgetItem([f"{role} ({side})", role, types.get(role, ""), area])
            it.setData(0, Qt.UserRole, ("domain", side))
            dom.addChild(it)
        fs = QtWidgets.QTreeWidgetItem(["free surface (z = 0)", "interface", types.get("interface", ""), ""])
        dom.addChild(fs)
        hull = QtWidgets.QTreeWidgetItem(["Hull faces", "", "", ""])
        self.tree.addTopLevelItem(hull)
        if self.prj.hull is not None:
            for f in self.prj.hull.faces:
                g = self.prj.face_group(f.index)
                role = self.prj.face_role(f.index)
                found = self.prj.FACE_ROLES.get(role, role) + (
                    "" if role in (g, "centre plane") or (role == "ship" and g == "ship") else f" — assigned to '{g}' by you"
                )
                it = QtWidgets.QTreeWidgetItem(
                    [f.name, g, "not meshed" if role == "centre plane" else types.get("ship", "wall"), f"{f.area:.4g}", found]
                )
                it.setData(0, Qt.UserRole, ("hull", f.index))
                hull.addChild(it)
        self.tree.expandAll()
        pairs = [f"{names[sd]} → {types.get(names[sd], '')}" for sd in bnd.DOMAIN_SIDES]
        pairs += [f"interface → {types.get('interface', '')}", f"ship → {types.get('ship', 'wall')}"]
        pairs += [f"{g} → {bnd.type_for_label(g, types)}" for g in bnd.hull_face_groups(self.prj.to_cfg())]
        self.summary.setText("Named selections and Fluent types:  " + "  ·  ".join(pairs))
        if self._current is not None:
            self.show_entity(self._current)
