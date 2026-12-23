"""Core 3D Viewport widget: hull, waterline plane, domain faces, lifecycle, and camera."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np
import pyvista as pv
import vtk
from qtpy import QtGui, QtWidgets
from qtpy.QtCore import Signal

from hullres.boundaries import SIDE_TO_NAME

from .. import theme
from ..cad import HullModel
from .blade_actors import BladeActorsMixin
from .gizmos import GizmoPickingMixin
from .results_actors import ResultsActorsMixin
from .scalar_bars import ScalarBarMixin

pv.global_theme.allow_empty_mesh = True
V = theme.VIEW
HULL_COLORS = {"dry": V["hull_dry"], "wet": V["hull_wet"], "ghost": V["hull_ghost"], "selected": V["selected"]}
ROLE_COLORS = V["roles"]


@dataclass
class Entity:
    kind: str          # 'hull' | 'domain'
    key: object        # hull face index | domain side ('x_min', ...)
    name: str
    actor: object
    base_color: str
    area: float = 0.0


class Viewport(QtWidgets.QWidget, ScalarBarMixin, GizmoPickingMixin, ResultsActorsMixin, BladeActorsMixin):
    facePicked = Signal(object)        # Entity (or None when clicking empty space)
    waterlineMoved = Signal(float)     # z in model frame, continuously while dragging
    waterlineReleased = Signal(float)  # z when the drag ends
    boiEdited = Signal(str)            # BOI name after a widget interaction
    boiReleased = Signal(str)          # BOI name after an affine widget release (the actor needs a redraw)

    def __init__(self, parent=None):
        super().__init__(parent)
        qpa = (QtGui.QGuiApplication.platformName() or "").lower()
        self._offscreen = qpa in ("offscreen", "minimal")

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        if self._offscreen:
            self.plotter = pv.Plotter(off_screen=True)
            placeholder = QtWidgets.QWidget(self)
            lay.addWidget(placeholder)
            if self.plotter.ren_win.GetInteractor() is None:
                iren_vtk = vtk.vtkRenderWindowInteractor()
                iren_vtk.SetRenderWindow(self.plotter.ren_win)
        else:
            from pyvistaqt import QtInteractor

            self.plotter = QtInteractor(self)
            lay.addWidget(self.plotter.interactor)
        self.plotter.set_background(V["background"])
        ax, ay, az = V["axes"]
        self.plotter.add_axes(line_width=2, color=V["text"], x_color=ax, y_color=ay, z_color=az)
        if not self._offscreen:
            self.plotter.enable_anti_aliasing("fxaa")

        self.entities: Dict[str, Entity] = {}
        self.hull_entities: List[Entity] = []
        self.domain_entities: Dict[str, Entity] = {}
        self._hull_polys: List[pv.PolyData] = []
        self._hull_whole = None
        self._ghost_poly = None
        self._ghost_actor = None
        self._wl_line_actor = None
        self._fs_actor = None
        self._disk_actor = self._disk_ring_actor = self._disk_label_actor = None
        self._other_disk_actors = []
        self._plane_widget = None
        self._box_widget = None
        self._affine_widget = None
        self._affine_actor = None
        self._boi_actors: Dict[str, object] = {}
        self._selected_entity: Optional[Entity] = None
        self._show_bois = True
        self._last_bois = None
        self._updating = False
        self.pick_enabled = True
        self._hull_matrix = np.eye(4)
        self._wl_interactive = True
        self._domain_visible = False
        self._scalar_bars: Dict[str, str] = {}
        self._bar_order: List[str] = []
        self._fs_delaunay_cache: Dict[tuple, pv.PolyData] = {}
        self._flow_cue_actors: List[object] = []

        self._picker = vtk.vtkCellPicker()
        self._picker.SetTolerance(0.004)
        self._picker.PickFromListOn()
        self._press_pos = None
        self._last_pick = None
        self.pick_candidates: List[Entity] = []
        iren = getattr(self.plotter, "iren", None)
        if iren is not None:
            try:
                iren.add_observer("LeftButtonPressEvent", self._on_press)
                iren.add_observer("LeftButtonReleaseEvent", self._on_release)
            except Exception:
                pass

    def _register(self, ent: Entity, pickable: bool = True) -> None:
        addr = ent.actor.GetAddressAsString("vtkActor")
        self.entities[addr] = ent
        if pickable:
            self._picker.AddPickList(ent.actor)

    def _unregister_all(self, kind: str) -> None:
        for addr, ent in list(self.entities.items()):
            if ent.kind == kind:
                self._picker.DeletePickList(ent.actor)
                self.plotter.remove_actor(ent.actor, render=False)
                del self.entities[addr]

    def render(self) -> None:
        self.plotter.render()

    def set_hull(self, hull: Optional[HullModel], matrix: Optional[np.ndarray] = None, z_wl: Optional[float] = None,
                 mirror_solid: bool = False) -> None:
        """Draw the hull faces; half hulls get a mirrored ghost (half domain) or solid twin (full domain)."""
        self._unregister_all("hull")
        self.hull_entities = []
        self._hull_polys = []
        for a in (self._ghost_actor, self._wl_line_actor):
            if a is not None:
                self.plotter.remove_actor(a, render=False)
        self._ghost_actor = self._wl_line_actor = None
        self._hull_whole = None
        if hull is None:
            self._clear_flow_cue()
            self.render()
            return
        self._hull_matrix = np.eye(4) if matrix is None else np.asarray(matrix, dtype=float)
        merged, raw = [], []
        for f in hull.faces:
            pd = f.polydata()
            raw.append(pd.copy())
            if matrix is not None:
                pd = pd.transform(self._hull_matrix, inplace=False)
            pd = pd.compute_normals(auto_orient_normals=False, consistent_normals=False, split_vertices=False)
            pd.cell_data["wet"] = np.zeros(pd.n_cells, dtype=np.int8)
            self._hull_polys.append(pd)
            actor = self.plotter.add_mesh(
                pd, scalars="wet", cmap=[HULL_COLORS["dry"], HULL_COLORS["wet"]], clim=[0, 1], show_scalar_bar=False,
                smooth_shading=True, specular=0.4, specular_power=20, name=f"hull_face_{f.index}", render=False, pickable=True,
            )
            ent = Entity("hull", f.index, f.name, actor, HULL_COLORS["dry"], area=f.area)
            self._register(ent)
            self.hull_entities.append(ent)
            merged.append(pd)
        self._hull_whole = pv.merge(merged) if len(merged) > 1 else merged[0].copy()
        whole_raw = pv.merge(raw) if len(raw) > 1 else raw[0].copy()
        b = whole_raw.bounds
        if b[2] >= -1e-6 * (b[1] - b[0]) or b[3] <= 1e-6 * (b[1] - b[0]):
            ghost = whole_raw.copy()
            ghost.points[:, 1] *= -1.0
            if matrix is not None:
                ghost = ghost.transform(self._hull_matrix, inplace=False)
            ghost.cell_data["wet"] = np.zeros(ghost.n_cells, dtype=np.int8)
            self._ghost_poly = ghost
            self._ghost_actor = self.plotter.add_mesh(
                ghost, scalars="wet", cmap=[HULL_COLORS["dry"] if mirror_solid else HULL_COLORS["ghost"], HULL_COLORS["wet"]],
                clim=[0, 1], show_scalar_bar=False, opacity=1.0 if mirror_solid else 0.45, smooth_shading=True,
                specular=0.4 if mirror_solid else 0.0, name="hull_ghost", render=False, pickable=False,
            )
        else:
            self._ghost_poly = None
        if z_wl is not None:
            self.update_wet_part(z_wl)
        self._update_flow_cue()
        self.render()

    def update_wet_part(self, z_wl: float) -> None:
        """Flag the cells below the waterline and draw the waterline curve."""
        if not self._hull_polys:
            return
        polys = list(self._hull_polys) + ([self._ghost_poly] if self._ghost_poly is not None else [])
        for pd in polys:
            zc = pd.cell_centers().points[:, 2] if "zc" not in pd.cell_data else pd.cell_data["zc"]
            if "zc" not in pd.cell_data:
                pd.cell_data["zc"] = zc
            pd.cell_data["wet"] = (zc <= z_wl).astype(np.int8)
            pd.Modified()
        if self._wl_line_actor is not None:
            self.plotter.remove_actor(self._wl_line_actor, render=False)
            self._wl_line_actor = None
        try:
            line = self._hull_whole.slice(normal=(0.0, 0.0, 1.0), origin=(0.0, 0.0, z_wl))
        except Exception:
            return
        if line.n_points:
            self._wl_line_actor = self.plotter.add_mesh(line, color=V["waterline"], line_width=3, name="waterline_curve", render=False, pickable=False)

    def set_face_colors(self, colors: Dict[int, str]) -> None:
        for ent in self.hull_entities:
            c = colors.get(ent.key, HULL_COLORS["dry"])
            ent.base_color = c
            if ent is not self._selected_entity:
                self._tint(ent, c)
        self.render()

    @staticmethod
    def _tint(ent: Entity, color: str) -> None:
        """Recolour an entity: hull faces keep their wet/dry map; domain faces change colour/opacity."""
        if ent.kind == "hull":
            lut = pv.LookupTable(cmap=[color, HULL_COLORS["wet"] if color == HULL_COLORS["dry"] else color], n_values=2)
            lut.scalar_range = (0, 1)
            ent.actor.mapper.lookup_table = lut
        else:
            ent.actor.prop.color = color
            ent.actor.prop.opacity = 0.55 if color == HULL_COLORS["selected"] else (0.08 if ent.key in ("y_min", "z_max") else 0.2)

    def set_waterline(self, z: float, bounds, on_move: Optional[Callable] = None) -> None:
        """Create (once) the draggable plane widget and place it at z."""
        if self._plane_widget is None:
            b = list(bounds)
            dz = 0.25 * (b[5] - b[4]) + 1e-3
            b[4] -= dz
            b[5] += dz

            def cb(normal, origin, widget):
                if self._updating:
                    return
                if getattr(self, "_locked", False) or not getattr(self, "_wl_interactive", True):
                    self._updating = True
                    try:
                        keep_z = float(getattr(self, "_lock_z", origin[2]))
                        widget.SetOrigin(float(origin[0]), float(origin[1]), keep_z)
                        widget.UpdatePlacement()
                    finally:
                        self._updating = False
                    return
                zz = float(origin[2])
                self._lock_z = zz
                self.update_wet_part(zz)
                self.waterlineMoved.emit(zz)

            self._lock_z = float(z)
            self._plane_widget = self.plotter.add_plane_widget(
                cb, normal="z", origin=(0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3]), z), bounds=b, factor=1.15,
                color=V["water_plane"], assign_to_axis="z", implicit=True, tubing=True, outline_translation=False,
                origin_translation=True, pass_widget=True, test_callback=False, interaction_event="always", outline_opacity=0.25,
            )
            self._plane_widget.AddObserver(
                "EndInteractionEvent",
                lambda w, e: None if (getattr(self, "_locked", False) or not getattr(self, "_wl_interactive", True))
                else self.waterlineReleased.emit(float(w.GetOrigin()[2])),
            )
            w = self._plane_widget
            try:
                plane_rgb = pv.Color(V["water_plane"]).float_rgb
                edge_rgb = pv.Color(V["plane_edges"]).float_rgb
                w.SetDrawPlane(1)
                w.GetPlaneProperty().SetColor(*plane_rgb)
                w.GetPlaneProperty().SetOpacity(0.28)
                w.GetSelectedPlaneProperty().SetColor(*pv.Color(V["hull_wet"]).float_rgb)
                w.GetSelectedPlaneProperty().SetOpacity(0.4)
                w.GetNormalProperty().SetOpacity(0.0)
                w.GetSelectedNormalProperty().SetOpacity(0.0)
                w.GetOutlineProperty().SetColor(*pv.Color(theme.C["navy_200"]).float_rgb)
                w.GetOutlineProperty().SetOpacity(0.6)
                w.GetEdgesProperty().SetColor(*edge_rgb)
                w.GetEdgesProperty().SetLineWidth(2)
                acts = self.plotter.renderer.GetActors()
                acts.InitTraversal()
                edges_prop = w.GetEdgesProperty().GetAddressAsString("vtkProperty")
                for _ in range(acts.GetNumberOfItems()):
                    a = acts.GetNextActor()
                    if a.GetProperty().GetAddressAsString("vtkProperty") == edges_prop:
                        a.GetMapper().ScalarVisibilityOff()
            except Exception:
                pass
        else:
            self._lock_z = float(z)
            self._updating = True
            try:
                o = list(self._plane_widget.GetOrigin())
                self._plane_widget.SetOrigin(o[0], o[1], z)
                self._plane_widget.UpdatePlacement()
            finally:
                self._updating = False
        if self._plane_widget is not None:
            if getattr(self, "_wl_interactive", True) and not self.mesh_shown:
                self._plane_widget.On()
            else:
                self._plane_widget.Off()
        self.update_wet_part(z)
        self._update_flow_cue()
        self.render()

    def set_waterline_interactive(self, on: bool) -> None:
        """Enable interactive waterline plane dragging only on Tow tank and Waterline pages."""
        self._wl_interactive = bool(on)
        pw = self._plane_widget
        if pw is None:
            return
        if self._wl_interactive and not self.mesh_shown:
            pw.On()
        else:
            pw.Off()
        self.render()

    def set_waterline_bounds(self, bounds) -> None:
        if self._plane_widget is None:
            return
        b = list(bounds)
        dz = 0.25 * (b[5] - b[4]) + 1e-3
        b[4] -= dz
        b[5] += dz
        o = list(self._plane_widget.GetOrigin())
        self._updating = True
        try:
            self._plane_widget.PlaceWidget(b)
            self._plane_widget.SetOrigin(0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3]), o[2])
            self._plane_widget.UpdatePlacement()
        finally:
            self._updating = False

    def set_domain(self, dm: dict, types: Dict[str, str], show: bool = True, side_names: Optional[Dict[str, str]] = None) -> None:
        """Six pickable faces of the domain (model frame) plus the free-surface quad."""
        names = side_names or SIDE_TO_NAME
        keep = self._selected_entity.key if (self._selected_entity is not None and self._selected_entity.kind == "domain") else None
        if keep is not None:
            self._selected_entity = None
        self._unregister_all("domain")
        self.domain_entities = {}
        if self._fs_actor is not None:
            self.plotter.remove_actor(self._fs_actor, render=False)
            self._fs_actor = None
        if not show:
            self.render()
            return
        x0, x1, y0, y1, z0, z1 = dm["x_min"], dm["x_max"], dm["y_min"], dm["y_max"], dm["z_min"], dm["z_max"]
        quads = {
            "x_min": [[x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [x0, y0, z1]],
            "x_max": [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]],
            "y_min": [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
            "y_max": [[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]],
            "z_min": [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]],
            "z_max": [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
        }
        full = names.get("y_min") == "side"
        for side, pts in quads.items():
            name = names[side]
            poly = pv.PolyData(np.array(pts, dtype=float), np.array([4, 0, 1, 2, 3]), deep=True)
            color = ROLE_COLORS.get(name, theme.C["ink_400"])
            opacity = 0.08 if (side == "z_max" or (side == "y_min" and not full)) else 0.2
            actor = self.plotter.add_mesh(
                poly, color=color, opacity=opacity, show_edges=True, edge_color=color, line_width=2,
                name=f"domain_{side}", render=False, pickable=True,
            )
            ent = Entity("domain", side, f"{name} ({types.get(name, '?')})", actor, color, area=float(poly.area))
            self._register(ent)
            self.domain_entities[side] = ent
        zf = dm["z_fs"]
        fs = pv.PolyData(np.array([[x0, y0, zf], [x1, y0, zf], [x1, y1, zf], [x0, y1, zf]], dtype=float), np.array([4, 0, 1, 2, 3]), deep=True)
        self._fs_actor = self.plotter.add_mesh(fs, color=V["free_surface"], opacity=0.25, name="free_surface", render=False, pickable=False)
        if keep is not None and keep in self.domain_entities:
            self.select_entity(self.domain_entities[keep])
        self.render()

    def set_locked(self, on: bool, z_wl: Optional[float] = None) -> None:
        """While a run is going the water plane and the box handles show their place and cannot be dragged."""
        self._locked = bool(on)
        if z_wl is not None:
            self._lock_z = float(z_wl)
        elif self._plane_widget is not None:
            self._lock_z = float(self._plane_widget.GetOrigin()[2])
        last = getattr(self, "_last_bois", None)
        if last is not None:
            self.set_bois(*last)

    def clear_all(self, render: bool = True) -> None:
        """Completely clear hull, domain, BOIs, gizmos, waterline plane, propeller disks, and all CFD result overlays."""
        self.clear_mesh(render=False)
        self.clear_hull_scalars(render=False)
        self.clear_free_surface(render=False)
        self.clear_flow_streamlines(render=False)
        self.clear_flow_vectors(render=False)
        self.clear_marks(render=False)
        self.clear_propeller_disk()
        self._clear_flow_cue()
        self._selected_entity = None
        self._unregister_all("hull")
        self._unregister_all("domain")
        self.hull_entities = []
        self.domain_entities = {}
        self._hull_polys = []
        self._hull_whole = None
        self._ghost_poly = None
        for attr in ("_ghost_actor", "_wl_line_actor", "_fs_actor"):
            a = getattr(self, attr, None)
            if a is not None:
                self.plotter.remove_actor(a, render=False)
                setattr(self, attr, None)
        for a in list(self._boi_actors.values()):
            self.plotter.remove_actor(a, render=False)
        self._boi_actors = {}
        self._last_bois = None
        self._clear_boi_widgets()
        if self._plane_widget is not None:
            try:
                self._plane_widget.Off()
                store = getattr(getattr(self.plotter, "widgets", None), "plane_widgets", None)
                if store is None:
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        store = getattr(self.plotter, "plane_widgets", None)
                if store is not None and self._plane_widget in store:
                    store.remove(self._plane_widget)
            except Exception:
                pass
            self._plane_widget = None
        for title in list(getattr(self.plotter, "scalar_bars", {}) or {}):
            try:
                self.plotter.remove_scalar_bar(title, render=False)
            except Exception:
                pass
        self._scalar_bars.clear()
        self._bar_order.clear()
        if render:
            self.render()

    def cleanup(self) -> None:
        """Disable VTK interactive widgets and close the underlying plotter cleanly."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        try:
            if self._plane_widget is not None:
                self._plane_widget.Off()
            self._clear_boi_widgets()
            self.plotter.close()
        except Exception:
            pass

    def closeEvent(self, ev) -> None:  # noqa: N802
        self.cleanup()
        super().closeEvent(ev)

    def view(self, which: str) -> None:
        pl = self.plotter
        {"iso": pl.view_isometric, "top": pl.view_xy, "side": lambda: pl.view_xz(negative=True), "front": lambda: pl.view_yz(negative=True),
         "bottom": lambda: pl.view_xy(negative=True)}[which]()
        pl.reset_camera()
        self.render()

    def fit(self) -> None:
        self.plotter.reset_camera()
        self.render()

    def screenshot(self, path: str) -> None:
        self.plotter.screenshot(path)

    def renderer_info(self) -> str:
        if getattr(self, "_offscreen", False):
            return "offscreen"
        try:
            return self.plotter.render_window.ReportCapabilities().split("\n")[1].split(":", 1)[1].strip()
        except Exception:
            return "unknown"
