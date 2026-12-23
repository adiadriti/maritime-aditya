"""Mesh, check markers, free-surface, hull scalar, flow-field, and propeller-disk overlays."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pyvista as pv

from .. import theme
from .scalar_bars import ScalarBarMixin

V = theme.VIEW


class ResultsActorsMixin:
    """Volume-mesh preview, hull check markers, CFD scalar/free-surface/flow overlays, and propeller disk."""

    MESH_COLORS = {"hull": "#D9DEE7", "centre": "#EEF3FA", "water": "#DCEFF7", "outer": "#F4F4F2"}

    def show_mesh(self, data: dict, offset: np.ndarray) -> dict:
        """Draw face zones of the volume mesh in the model frame while hiding CAD hull, domain, and gizmos."""
        self.clear_mesh(render=False)
        off = np.asarray(offset, dtype=float)
        actors, n = {}, 0
        for key, g in (data.get("groups") or {}).items():
            poly = pv.PolyData(np.asarray(g["points"], dtype=float) + off, np.asarray(g["faces"]), deep=True)
            actors[key] = self.plotter.add_mesh(
                poly, color=self.MESH_COLORS.get(key, "#EEEEEE"), show_edges=True, edge_color="#22304D", line_width=1,
                lighting=(key == "hull"), smooth_shading=False, name=f"volume_mesh_{key}", render=False, pickable=False,
            )
            n += int(poly.n_cells)
        hidden = []
        for a in ([e.actor for e in self.hull_entities] + [e.actor for e in self.domain_entities.values()]
                  + [self._ghost_actor, self._fs_actor, self._wl_line_actor]):
            if a is not None and actors:
                hidden.append((a, bool(a.GetVisibility())))
                a.SetVisibility(False)
        self._mesh_actors, self._mesh_hidden = actors, hidden
        if actors:
            self._mesh_bois_were = self._show_bois
            if self._show_bois:
                self._show_bois = False
                if self._last_bois is not None:
                    self.set_bois(*self._last_bois)
            pw = self._plane_widget
            self._mesh_plane_was = bool(pw.GetEnabled()) if pw is not None else False
            if self._mesh_plane_was:
                pw.Off()
        self.render()
        return {"faces": n, "groups": list(actors)}

    def clear_mesh(self, render: bool = True) -> None:
        for a in (getattr(self, "_mesh_actors", None) or {}).values():
            self.plotter.remove_actor(a, render=False)
        for a, vis in getattr(self, "_mesh_hidden", None) or []:
            try:
                a.SetVisibility(vis)
            except Exception:
                pass
        self._mesh_actors, self._mesh_hidden = {}, []
        if getattr(self, "_mesh_plane_was", False) and self._plane_widget is not None and getattr(self, "_wl_interactive", True):
            self._plane_widget.On()
        self._mesh_plane_was = False
        if getattr(self, "_mesh_bois_were", False) and not self._show_bois:
            self._show_bois = True
            if self._last_bois is not None:
                self.set_bois(*self._last_bois)
        self._mesh_bois_were = False
        if render:
            self.render()

    @property
    def mesh_shown(self) -> bool:
        return bool(getattr(self, "_mesh_actors", None))

    def show_marks(self, points: np.ndarray, color: str = "#D92D20") -> None:
        """Markers at the places a hull check found."""
        self.clear_marks(render=False)
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        if len(pts):
            self._marks_actor = self.plotter.add_points(
                pv.PolyData(pts, deep=True), color=color, point_size=12, render_points_as_spheres=True,
                name="check_marks", pickable=False, render=False,
            )
        self.render()

    def clear_marks(self, render: bool = True) -> None:
        if getattr(self, "_marks_actor", None) is not None:
            self.plotter.remove_actor(self._marks_actor, render=False)
            self._marks_actor = None
            if render:
                self.render()

    def show_free_surface(self, points_cfd: np.ndarray, offset: np.ndarray, mirror: bool = True,
                          source_path: Optional[Path] = None) -> None:
        """Draw the computed free surface (x, y, z points from the post stage) coloured by elevation."""
        self.clear_free_surface(render=False)
        cache_key = None
        if source_path is not None:
            p = Path(source_path)
            try:
                cache_key = (str(p.resolve()), p.stat().st_mtime, bool(mirror))
            except OSError:
                cache_key = None
        surf_cfd = self._fs_delaunay_cache.get(cache_key) if cache_key is not None else None
        if surf_cfd is None:
            pts = np.asarray(points_cfd, dtype=float)[:, :3]
            if mirror:
                m = pts.copy()
                m[:, 1] *= -1.0
                pts = np.vstack([pts, m[m[:, 1] < -1e-9]])
            cloud = pv.PolyData(pts, deep=True)
            cloud["elevation [m]"] = pts[:, 2]
            try:
                surf_cfd = cloud.delaunay_2d(alpha=0.0)
            except Exception:
                surf_cfd = cloud
            if cache_key is not None:
                if len(self._fs_delaunay_cache) > 8:
                    self._fs_delaunay_cache.clear()
                self._fs_delaunay_cache[cache_key] = surf_cfd.copy()
        surf = surf_cfd.copy()
        surf.points = surf.points + np.asarray(offset, dtype=float)
        bar_args = ScalarBarMixin._register_scalar_bar(self, "free_surface", "wave elevation [m]")
        bar_args["fmt"] = "%.3f"
        self._fs_result_actor = self.plotter.add_mesh(
            surf, scalars="elevation [m]", cmap="jet", smooth_shading=True, opacity=0.95,
            name="cfd_free_surface", render=False, pickable=False, scalar_bar_args=bar_args,
        )
        ScalarBarMixin._layout_scalar_bars(self)
        if self._fs_actor is not None:
            self._fs_actor.SetVisibility(False)
        self.render()

    def show_free_surface_csv(self, csv_path: Path, offset: np.ndarray, mirror: bool = True) -> int:
        """Load or reuse cached Delaunay free surface from post/free_surface_elevation.csv; returns point count."""
        p = Path(csv_path)
        cache_key = (str(p.resolve()), p.stat().st_mtime, bool(mirror))
        cached = self._fs_delaunay_cache.get(cache_key)
        if cached is not None:
            self.show_free_surface(np.zeros((0, 3)), offset, mirror=mirror, source_path=p)
            return int(cached.n_points)
        pts = np.loadtxt(p, delimiter=",", skiprows=1)
        self.show_free_surface(pts, offset, mirror=mirror, source_path=p)
        return int(len(pts))

    def clear_free_surface(self, render: bool = True) -> None:
        """Remove any CSV or VTP free-surface result overlay and its scalar bar."""
        for attr in ("_fs_result_actor", "_fs_cfd_actor"):
            a = getattr(self, attr, None)
            if a is not None:
                self.plotter.remove_actor(a, render=False)
                setattr(self, attr, None)
        ScalarBarMixin._remove_scalar_bar(self, "free_surface")
        flat = getattr(self, "_fs_actor", None)
        if flat is not None:
            flat.SetVisibility(bool(getattr(self, "_domain_visible", False)))
        if render:
            self.render()

    def show_hull_scalars(self, path, offset: np.ndarray, matrix: Optional[np.ndarray] = None, name: str = "y+",
                          log_scale: bool = True, mirror: bool = True) -> Optional[dict]:
        """Draw a post-stage hull surface coloured by a cell scalar on top of the CAD faces."""
        self.clear_hull_scalars(render=False)
        p = str(path)
        try:
            if p.endswith(".npz"):
                d = np.load(p)
                poly = pv.PolyData(np.asarray(d["vertices"], dtype=float), np.asarray(d["connectivity"]), deep=True)
                key = [k for k in d.files if k not in ("vertices", "connectivity")]
                if key:
                    poly.cell_data[name] = np.asarray(d[key[0]], dtype=float)
            else:
                poly = pv.read(p)
        except Exception:
            self.render()
            return None
        if name not in poly.array_names:
            self.render()
            return None
        poly = poly.copy()
        poly.points = poly.points + np.asarray(offset, dtype=float)
        if mirror:
            m = poly.copy()
            m.points[:, 1] = 2.0 * float(offset[1]) - m.points[:, 1]
            poly = poly.merge(m)
        vals = np.asarray(poly[name], dtype=float)
        vals = vals[np.isfinite(vals) & ((vals > 0) if log_scale else np.ones(vals.shape, dtype=bool))]
        if vals.size == 0:
            self.render()
            return None
        clim = [float(np.percentile(vals, 1)), float(np.percentile(vals, 99))]
        if not log_scale and clim[0] < 0 < clim[1]:
            m = max(abs(clim[0]), abs(clim[1]))
            clim = [-m, m]
        if clim[1] <= clim[0]:
            clim = [float(vals.min()), float(vals.max()) + 1e-9]
        for ent in self.hull_entities:
            ent.actor.SetVisibility(False)
        if self._ghost_actor is not None:
            self._ghost_actor.SetVisibility(False)
        self._scalar_bar_title = f"wall {name}" if name == "y+" else name
        bar_args = ScalarBarMixin._register_scalar_bar(self, "hull", self._scalar_bar_title)
        bar_args["fmt"] = "%.0f" if name == "y+" else "%.3g"
        self._scalar_actor = self.plotter.add_mesh(
            poly, scalars=name, cmap="jet" if name in ("y+", "yplus", "wall_shear") else "coolwarm", clim=clim,
            log_scale=log_scale and clim[0] > 0, smooth_shading=False, name="hull_scalars", render=False, pickable=False,
            nan_color="#D1D5DB", scalar_bar_args=bar_args,
        )
        ScalarBarMixin._layout_scalar_bars(self)
        self.render()
        return {"min": float(vals.min()), "max": float(vals.max()), "clim": clim, "n": int(poly.n_cells)}

    def clear_hull_scalars(self, render: bool = True) -> None:
        a = getattr(self, "_scalar_actor", None)
        if a is not None:
            self.plotter.remove_actor(a, render=False)
            self._scalar_actor = None
        ScalarBarMixin._remove_scalar_bar(self, "hull")
        for title in ("y+", getattr(self, "_scalar_bar_title", None)):
            if title:
                try:
                    self.plotter.remove_scalar_bar(title, render=False)
                except Exception:
                    pass
        for ent in self.hull_entities:
            ent.actor.SetVisibility(not self.mesh_shown)
        if self._ghost_actor is not None:
            self._ghost_actor.SetVisibility(not self.mesh_shown)
        if render:
            self.render()

    def show_cfd_free_surface(self, path, offset: np.ndarray, mirror: bool = True) -> Optional[dict]:
        """Draw the CFD free surface (post/free_surface.vtp, CFD frame) coloured by its elevation."""
        self.clear_free_surface(render=False)
        try:
            poly = pv.read(str(path))
        except Exception:
            self.render()
            return None
        if "elevation" not in poly.array_names:
            poly = poly.copy()
            poly.point_data["elevation"] = np.asarray(poly.points)[:, 2]
        poly = poly.copy()
        poly.points = poly.points + np.asarray(offset, dtype=float)
        if mirror:
            m = poly.copy()
            m.points[:, 1] = 2.0 * float(offset[1]) - m.points[:, 1]
            poly = poly.merge(m)
        z = np.asarray(poly["elevation"], dtype=float)
        z = z[np.isfinite(z)]
        if z.size == 0:
            self.render()
            return None
        lim = float(np.percentile(np.abs(z), 99.5)) or 1e-6
        bar_args = ScalarBarMixin._register_scalar_bar(self, "free_surface", "free-surface elevation [m]")
        bar_args["fmt"] = "%.3f"
        self._fs_cfd_actor = self.plotter.add_mesh(
            poly, scalars="elevation", cmap="jet", clim=[-lim, lim], smooth_shading=True, name="cfd_free_surface_vtp",
            render=False, pickable=False, opacity=0.95, scalar_bar_args=bar_args,
        )
        ScalarBarMixin._layout_scalar_bars(self)
        flat = getattr(self, "_fs_actor", None)
        if flat is not None:
            flat.SetVisibility(False)
        self.render()
        return {"n": int(poly.n_points), "min": float(z.min()), "max": float(z.max())}

    def clear_cfd_free_surface(self, render: bool = True) -> None:
        self.clear_free_surface(render=render)

    def show_flow_streamlines(self, d: Optional[dict], offset: np.ndarray) -> Optional[dict]:
        """Draw 3-D streamlines (flow_browser.streamlines_3d, CFD frame) coloured by u/V; None hides."""
        self.clear_flow_streamlines(render=False)
        if not d:
            self.render()
            return None
        pts = np.asarray(d["points"], dtype=float) + np.asarray(offset, dtype=float)
        o = np.asarray(d["offsets"], dtype=int)
        u = np.asarray(d["u"], dtype=float)
        bounds = list(zip(o[:-1], o[1:]))
        if d.get("mirror"):
            m = pts.copy()
            m[:, 1] = 2.0 * float(offset[1]) - m[:, 1]
            n0 = len(pts)
            pts, u = np.vstack([pts, m]), np.concatenate([u, u])
            bounds += [(a + n0, b + n0) for a, b in zip(o[:-1], o[1:])]
        lines = []
        for a, b in bounds:
            if b - a >= 2:
                lines += [int(b - a)] + list(range(int(a), int(b)))
        if not lines:
            self.render()
            return None
        poly = pv.PolyData(pts, deep=True)
        poly.lines = np.asarray(lines, dtype=np.int64)
        poly.point_data["u/V"] = np.where(np.isfinite(u), u, 1.0)
        bar_args = ScalarBarMixin._register_scalar_bar(self, "streamlines", "streamlines u/V")
        bar_args["fmt"] = "%.2f"
        self._sl_actor = self.plotter.add_mesh(
            poly, scalars="u/V", cmap="viridis", clim=[0.3, 1.1], line_width=2.5, name="flow_streamlines",
            render=False, pickable=False, scalar_bar_args=bar_args,
        )
        ScalarBarMixin._layout_scalar_bars(self)
        self.render()
        return {"lines": len(bounds), "points": int(len(pts))}

    def clear_flow_streamlines(self, render: bool = True) -> None:
        a = getattr(self, "_sl_actor", None)
        if a is not None:
            self.plotter.remove_actor(a, render=False)
            self._sl_actor = None
        ScalarBarMixin._remove_scalar_bar(self, "streamlines")
        if render:
            self.render()

    def show_flow_vectors(self, d: Optional[dict], offset: np.ndarray) -> Optional[dict]:
        """Draw a plane's in-plane flow as 3-D arrows coloured by u/V; None hides."""
        self.clear_flow_vectors(render=False)
        if not d or len(d.get("points", [])) == 0:
            self.render()
            return None
        pts = np.asarray(d["points"], dtype=float) + np.asarray(offset, dtype=float)
        vec = np.asarray(d["vectors"], dtype=float)
        sp = np.linalg.norm(vec, axis=1)
        ref = float(np.percentile(sp[sp > 0], 90)) if np.any(sp > 0) else 1.0
        poly = pv.PolyData(pts, deep=True)
        poly.point_data["vectors"] = vec
        u = np.asarray(d.get("u", np.full(len(pts), np.nan)), dtype=float)
        poly.point_data["u/V"] = np.where(np.isfinite(u), u, 1.0)
        arrows = poly.glyph(
            orient="vectors", scale="vectors", factor=0.9 * float(d.get("spacing") or 0.01) / (ref or 1.0),
            geom=pv.Arrow(tip_length=0.35, tip_radius=0.12, shaft_radius=0.04),
        )
        self._vec_actor = self.plotter.add_mesh(
            arrows, scalars="u/V" if "u/V" in arrows.array_names else None, cmap="viridis", clim=[0.3, 1.1],
            name="flow_vectors", render=False, pickable=False, show_scalar_bar=False,
        )
        self.render()
        return {"arrows": int(len(pts)), "label": d.get("label", "")}

    def clear_flow_vectors(self, render: bool = True) -> None:
        a = getattr(self, "_vec_actor", None)
        if a is not None:
            self.plotter.remove_actor(a, render=False)
            self._vec_actor = None
        if render:
            self.render()

    def show_propeller_disk(self, disk, offset: np.ndarray, values_path=None, visible: bool = True, tag: bool = False, others=None) -> None:
        """Propeller disk at its CFD-frame position, optionally coloured by nominal wake u/V."""
        from hullres import wake as wk

        self.clear_propeller_disk()
        if disk is None:
            return
        surf = None
        if values_path and str(values_path).endswith(".vtp"):
            try:
                surf = pv.read(str(values_path))
                surf.points = surf.points + np.asarray(offset, dtype=float)
                if "u/V" not in surf.array_names:
                    surf = None
            except Exception:
                surf = None
        self._disk_has_scalars = surf is not None
        if surf is not None:
            bar_args = ScalarBarMixin._register_scalar_bar(self, "disk", "u / V") if visible else None
            if bar_args is not None:
                bar_args["fmt"] = "%.2f"
            self._disk_actor = self.plotter.add_mesh(
                surf, scalars="u/V", cmap="jet", clim=[0.3, 1.05], name="propeller_disk", render=False, pickable=False,
                show_scalar_bar=bool(visible), scalar_bar_args=bar_args,
            )
            ScalarBarMixin._layout_scalar_bars(self)
        else:
            surf = wk.disk_polydata(disk, offset=offset)
            self._disk_actor = self.plotter.add_mesh(surf, color=V["boi_widget"], opacity=0.55, show_edges=False, name="propeller_disk", render=False, pickable=False)
        ring = surf.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False, non_manifold_edges=False)
        self._disk_ring_actor = self.plotter.add_mesh(ring, color=V["boi_widget"], line_width=4, name="propeller_ring", render=False, pickable=False)
        self._other_disk_actors = []
        for k, od in enumerate(others or []):
            osurf = wk.disk_polydata(od, offset=offset)
            a1 = self.plotter.add_mesh(osurf, color=V["boi_widget"], opacity=0.35, show_edges=False, name=f"propeller_disk_{k + 2}", render=False, pickable=False)
            oring = osurf.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False, non_manifold_edges=False)
            a2 = self.plotter.add_mesh(oring, color=V["boi_widget"], line_width=4, name=f"propeller_ring_{k + 2}", render=False, pickable=False)
            self._other_disk_actors += [a1, a2]
        c = np.array([disk.x, disk.y, disk.z], dtype=float) + np.asarray(offset, dtype=float)
        self._disk_center, self._disk_radius = c, float(disk.radius)
        try:
            self._disk_label_actor = self.plotter.add_point_labels(
                np.array([c + np.array([0.0, 0.0, -1.15 * disk.radius])]), [f"propeller plane  D {disk.diameter:.3g} m"], font_size=12,
                text_color=V["text"], shape="rounded_rect", shape_color="white", shape_opacity=0.85, show_points=False, always_visible=True,
                name="propeller_label", render=False, pickable=False,
            )
        except Exception:
            self._disk_label_actor = None
        for a in [self._disk_actor, self._disk_ring_actor] + list(getattr(self, "_other_disk_actors", [])):
            if a is not None:
                a.SetVisibility(visible)
        if self._disk_label_actor is not None:
            self._disk_label_actor.SetVisibility(bool(visible and tag))
        self.render()

    def focus_propeller(self) -> bool:
        """Bring the propeller plane to the middle of the view, three diameters wide, with its name tag."""
        c, r = getattr(self, "_disk_center", None), getattr(self, "_disk_radius", None)
        if c is None or not r or getattr(self, "_disk_actor", None) is None:
            return False
        self.set_propeller_visible(True, tag=True)
        k = 3.0 * r
        self.plotter.view_isometric()
        self.plotter.reset_camera(bounds=(c[0] - k, c[0] + k, c[1] - k, c[1] + k, c[2] - k, c[2] + k))
        self.render()
        return True

    def clear_propeller_disk(self) -> None:
        for attr in ("_disk_actor", "_disk_ring_actor", "_disk_label_actor"):
            a = getattr(self, attr, None)
            if a is not None:
                self.plotter.remove_actor(a, render=False)
                setattr(self, attr, None)
        for a in getattr(self, "_other_disk_actors", []) or []:
            try:
                self.plotter.remove_actor(a, render=False)
            except Exception:
                pass
        self._other_disk_actors = []
        self._disk_has_scalars = False
        ScalarBarMixin._remove_scalar_bar(self, "disk")
        try:
            self.plotter.remove_scalar_bar("u / V", render=False)
        except Exception:
            pass

    def set_propeller_visible(self, visible: bool, tag: bool = False) -> None:
        """The disk and its ring; the name tag only with ``tag`` (the user asked to see the plane)."""
        for a in [getattr(self, "_disk_actor", None), getattr(self, "_disk_ring_actor", None)] + list(getattr(self, "_other_disk_actors", []) or []):
            if a is not None:
                a.SetVisibility(visible)
        lab = getattr(self, "_disk_label_actor", None)
        if lab is not None:
            lab.SetVisibility(bool(visible and tag))
        if not visible:
            ScalarBarMixin._remove_scalar_bar(self, "disk")
            try:
                self.plotter.remove_scalar_bar("u / V", render=False)
            except Exception:
                pass
        self.render()

    @property
    def propeller_tag_shown(self) -> bool:
        lab = getattr(self, "_disk_label_actor", None)
        return lab is not None and bool(lab.GetVisibility())
