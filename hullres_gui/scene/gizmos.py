"""BOI box/affine gizmos, ray-click face picking, and per-page overlay visibility."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, List, Optional

import numpy as np
import vtk

from hullres import bois as boi_mod

from .. import theme

if TYPE_CHECKING:
    from .viewport import Entity

V = theme.VIEW
HULL_COLORS = {"dry": V["hull_dry"], "wet": V["hull_wet"], "ghost": V["hull_ghost"], "selected": V["selected"]}


class GizmoPickingMixin:
    """Interactive BOI gizmo widgets, cell-picker click cycling, and overlay visibility."""

    def set_bois(self, bois: List[boi_mod.BOI], offset: np.ndarray, selected: Optional[str], gizmo: bool = False) -> None:
        self._last_bois = (list(bois), np.asarray(offset, dtype=float).copy(), selected, gizmo)
        for a in self._boi_actors.values():
            self.plotter.remove_actor(a, render=False)
        self._boi_actors = {}
        self._clear_boi_widgets()
        if not self._show_bois:
            self.render()
            return
        off = np.asarray(offset, dtype=float)
        for b in bois:
            pd = b.preview_polydata().translate(off, inplace=False)
            is_sel = b.name == selected
            color = V["boi"] if b.enabled else theme.C["ink_400"]
            if is_sel and b.shape == "box" and not gizmo and not getattr(self, "_locked", False):
                # the box widget draws the selected box itself
                self._make_box_widget(b, off)
                continue
            actor = self.plotter.add_mesh(
                pd, color=color, opacity=0.35 if is_sel else 0.12, show_edges=True, edge_color=color,
                line_width=3 if is_sel else 1, name=f"boi_{b.name}", render=False, pickable=False,
            )
            self._boi_actors[b.name] = actor
            if is_sel and not getattr(self, "_locked", False):
                self._make_affine_widget(b, actor, off)
        self.render()

    def _clear_boi_widgets(self) -> None:
        if self._box_widget is not None:
            try:
                self._box_widget.Off()
                store = getattr(getattr(self.plotter, "widgets", None), "box_widgets", None)
                if store is None:
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        store = self.plotter.box_widgets
                store.remove(self._box_widget)
            except Exception:
                pass
            self._box_widget = None
        if self._affine_widget is not None:
            try:
                self._affine_widget.remove()
            except Exception:
                pass
            self._affine_widget = None
            self._affine_actor = None

    def _make_box_widget(self, b: boi_mod.BOI, off: np.ndarray) -> None:
        cx, cy, cz = np.asarray(b.center) + off
        lx, ly, lz = b.size
        bounds = [cx - lx / 2, cx + lx / 2, cy - ly / 2, cy + ly / 2, cz - lz / 2, cz + lz / 2]

        def cb(poly, widget):
            if self._updating:
                return
            p = np.asarray(poly.points, dtype=float)[:8]
            c = p.mean(axis=0) - off
            ex, ey, ez = p[1] - p[0], p[3] - p[0], p[4] - p[0]
            b.center = [float(c[0]), float(c[1]), float(c[2])]
            b.size = [float(np.linalg.norm(ex)), float(np.linalg.norm(ey)), float(np.linalg.norm(ez))]
            b.yaw_deg = float(math.degrees(math.atan2(ex[1], ex[0])))
            self.boiEdited.emit(b.name)

        self._updating = True
        try:
            self._box_widget = self.plotter.add_box_widget(
                cb, bounds=bounds, factor=1.0, rotation_enabled=True, color=V["boi_widget"],
                pass_widget=True, interaction_event="always", outline_translation=True,
            )
            if abs(b.yaw_deg) > 1e-9:
                t = vtk.vtkTransform()
                t.Translate(cx, cy, cz)
                t.RotateZ(b.yaw_deg)
                t.Translate(-cx, -cy, -cz)
                self._box_widget.SetTransform(t)
            try:
                self._box_widget.GetFaceProperty().SetOpacity(0.15)
                self._box_widget.GetSelectedFaceProperty().SetOpacity(0.35)
                self._box_widget.GetOutlineProperty().SetLineWidth(3)
            except Exception:
                pass
        finally:
            self._updating = False

    def _make_affine_widget(self, b: boi_mod.BOI, actor, off: np.ndarray) -> None:
        def on_release(matrix):
            M = np.asarray(matrix, dtype=float).reshape(4, 4)
            yaw = math.degrees(math.atan2(M[1, 0], M[0, 0]))
            if b.shape == "wedge":
                a = np.array([b.apex[0], b.apex[1], 0.0]) + off
                a2 = (M @ np.append(a, 1.0))[:3] - off
                b.apex = [float(a2[0]), float(a2[1])]
                dz = float(M[2, 3])
                b.z_range = [b.z_range[0] + dz, b.z_range[1] + dz]
            else:
                c = np.asarray(b.center) + off
                c2 = (M @ np.append(c, 1.0))[:3] - off
                b.center = [float(c2[0]), float(c2[1]), float(c2[2])]
            if b.shape != "cylinder":
                b.yaw_deg = float(b.yaw_deg + yaw)
            actor.user_matrix = np.eye(4)
            self.boiEdited.emit(b.name)
            self.boiReleased.emit(b.name)

        try:
            self._affine_widget = self.plotter.add_affine_transform_widget(actor, release_callback=on_release, scale=0.25)
            self._affine_actor = actor
        except Exception as exc:  # pragma: no cover - older PyVista
            print("affine widget unavailable:", exc)

    def _on_press(self, obj, event):
        self._press_pos = self.plotter.iren.interactor.GetEventPosition()

    def _on_release(self, obj, event):
        if not self.pick_enabled or self._press_pos is None:
            return
        x, y = self.plotter.iren.interactor.GetEventPosition()
        px, py = self._press_pos
        self._press_pos = None
        if abs(x - px) > 4 or abs(y - py) > 4:
            return
        self.pick_at(x, y)

    def pick_at(self, x: int, y: int) -> Optional[Entity]:
        """Pick the entity under pixel (x, y); hull faces win over domain faces, nearest first, cycling on repeat clicks."""
        ren = self.plotter.renderer
        self._picker.Pick(x, y, 0, ren)
        props, pos = self._picker.GetProp3Ds(), self._picker.GetPickedPositions()
        cam = np.array(ren.GetActiveCamera().GetPosition())
        cands = []
        for i in range(props.GetNumberOfItems()):
            a = props.GetItemAsObject(i)
            ent = self.entities.get(a.GetAddressAsString("vtkActor"))
            if ent is not None:
                cands.append((ent, float(np.linalg.norm(np.array(pos.GetPoint(i)) - cam))))
        cands.sort(key=lambda c: (0 if c[0].kind == "hull" else 1, c[1]))
        names = [c[0].name for c in cands]
        same_spot = (
            self._last_pick is not None
            and abs(self._last_pick[0] - x) <= 4
            and abs(self._last_pick[1] - y) <= 4
            and self._last_pick[2] == names
        )
        idx = (self._last_pick[3] + 1) % len(cands) if (same_spot and cands) else 0
        self._last_pick = (x, y, names, idx) if cands else None
        ent = cands[idx][0] if cands else None
        self.pick_candidates = [c[0] for c in cands]
        self.select_entity(ent)
        self.facePicked.emit(ent)
        return ent

    def pick_world_point(self, p) -> Optional[Entity]:
        """Pick whatever is drawn at the screen position of a world point (used by tests)."""
        ren = self.plotter.renderer
        ren.SetWorldPoint(float(p[0]), float(p[1]), float(p[2]), 1.0)
        ren.WorldToDisplay()
        x, y, _ = ren.GetDisplayPoint()
        return self.pick_at(int(round(x)), int(round(y)))

    def select_entity(self, ent: Optional[Entity]) -> None:
        if self._selected_entity is not None and self._selected_entity.actor is not None:
            try:
                self._tint(self._selected_entity, self._selected_entity.base_color)
            except Exception:
                pass
        self._selected_entity = ent
        if ent is not None:
            self._tint(ent, HULL_COLORS["selected"])
        self.render()

    def set_overlays(self, domain: bool = True, bois: bool = True) -> None:
        """Per-page visibility: the domain faces/free surface and the BOI previews + widgets."""
        self._domain_visible = bool(domain)
        for ent in self.domain_entities.values():
            ent.actor.SetVisibility(domain)
        if self._fs_actor is not None:
            has_res_fs = getattr(self, "_fs_result_actor", None) is not None or getattr(self, "_fs_cfd_actor", None) is not None
            self._fs_actor.SetVisibility(domain and not has_res_fs)
        if bois != self._show_bois:
            self._show_bois = bois
            if self._last_bois is not None:
                self.set_bois(*self._last_bois)
                return
        self.render()
