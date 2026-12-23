"""Synchronisation between Project state, workflow pages, and the 3D Viewport."""

from __future__ import annotations

import os

import numpy as np

os.environ.setdefault("QT_API", "pyside6")
from qtpy import QtWidgets  # noqa: E402
from qtpy.QtCore import Qt  # noqa: E402

from .. import theme  # noqa: E402
from .nav import PAGES  # noqa: E402


class SceneSyncMixin:
    """Page transitions, project-to-viewport updates, viewport-to-project signals, and result/mesh overlays."""

    def _page_changed(self, row: int) -> None:
        self.pages.setCurrentIndex(row)
        page = PAGES[row]
        self.viewport.set_waterline_interactive(page in ("Tow tank", "Waterline"))
        if page != "Mesh" and self.viewport.mesh_shown:
            self._hide_mesh()
        if page == "Solve":
            self._refresh_continue()
        elif page == "Mesh" and not self.viewport.mesh_shown:
            self._refresh_mesh_note()
        if self.help.isVisible():
            self.help.show_page(page)
        show_dom = self.act_domain.isChecked() and page not in ("Tow tank", "Geometry", "Waterline", "Studies")
        if show_dom and not self.viewport.domain_entities:
            self._refresh_domain()
        self.viewport.set_overlays(domain=show_dom, bois=page in ("Domain & BOI", "Mesh"))
        if page != "Results":
            self._wake_on = False
        if page != "Blade design":
            self.viewport.clear_designed_propeller(render=False)
        elif getattr(self.p_blade, "last_result", None) is not None:
            self.p_blade._emit_3d_update()
        self._propeller_default()
        if page != "Results":
            self.viewport.clear_hull_scalars()
            self.viewport.clear_free_surface(render=False)
            self.viewport.clear_flow_streamlines(render=False)
            self.viewport.clear_flow_vectors()
            self.p_res.flow_card.reset_3d()
        if page in ("Tow tank", "Geometry", "Waterline", "Studies") and self.prj.full is not None:
            self.fit_hull()
        elif page in ("Domain & BOI", "Boundaries"):
            self.act_domain.setChecked(True)
            self.viewport.fit()
        elif page == "Checks":
            if self.p_chk.env_report is None:
                self.p_chk.run_env(background=True)
        elif page == "Runs":
            self.p_runs.refresh()
        elif page == "Results":
            self.p_res.refresh_cfd()
            csv = self._work_dir() / "post" / "free_surface_elevation.csv"
            if csv.exists():
                try:
                    n_pts = self.viewport.show_free_surface_csv(csv, self.prj.offset, mirror=not self.prj.full_domain)
                    self.log(f"free-surface elevation shown from {csv.name} ({n_pts} points)")
                except Exception as exc:
                    self.log(f"free surface not shown: {exc}")

    def fit_all(self) -> None:
        self._propeller_default()
        self.viewport.fit()

    def fit_hull(self) -> None:
        if self.prj.full is None:
            return
        self._propeller_default()
        b = self.prj.full.bounds
        self.viewport.plotter.reset_camera(bounds=[b[0, 0], b[1, 0], b[0, 1], b[1, 1], b[0, 2], b[1, 2]])
        self.viewport.render()

    def _follow_hull(self, what: str) -> None:
        """The derived refinement box follows the waterline and the speed."""
        if what in ("waterline", "speed", "sweep", "domain"):
            try:
                self.prj.refresh_auto_bois()
            except Exception as exc:
                self.console.appendPlainText(f"[gui] derived boxes: {exc}")

    def _on_changed(self, what: str) -> None:
        self._follow_hull(what)
        if what == "hull":
            self._refresh_hull()
            self._refresh_domain()
            self._refresh_bois()
            self._refresh_propeller()
        elif what == "waterline":
            if self.prj.full is not None:
                self.viewport.set_waterline(self.prj.z_wl, self._hull_bounds())
            self._refresh_domain()
            self._refresh_bois()
            self._refresh_propeller()
        elif what == "domain":
            self._refresh_domain()
        elif what == "bois":
            self._refresh_bois()
        elif what == "boundaries":
            self._refresh_domain()
            self._refresh_face_colors()
        elif what == "propeller":
            self._refresh_propeller()
        elif what == "project":
            self.p_res.set_work_dir(self._work_dir())
            self._refresh_continue()
        self._status()
        self._title()

    def _hull_bounds(self):
        b = self.prj.full.bounds
        return [b[0, 0], b[1, 0], b[0, 1], b[1, 1], b[0, 2], b[1, 2]]

    def _refresh_hull(self) -> None:
        self.viewport.clear_marks(render=False)
        if self.prj.hull is None or self.prj.full is None:
            self.viewport.clear_all()
            return
        page = PAGES[max(0, self.nav.currentRow())]
        self.viewport.set_hull(self.prj.hull, self.prj.trim_matrix(), self.prj.z_wl, mirror_solid=self.prj.full_domain)
        self.viewport.set_waterline(self.prj.z_wl, self._hull_bounds())
        self.viewport.set_waterline_bounds(self._hull_bounds())
        self.viewport.set_waterline_interactive(page in ("Tow tank", "Waterline"))
        self._refresh_face_colors()
        self.viewport.view("iso")
        self.fit_hull()

    def _refresh_domain(self) -> None:
        if self.prj.full is None:
            return
        page = PAGES[self.nav.currentRow()] if self.nav.currentRow() >= 0 else ""
        self.viewport.set_domain(
            self.prj.domain_model(), self.prj.boundary_types(),
            show=self.act_domain.isChecked() and page not in ("Tow tank", "Geometry", "Waterline", "Studies"),
            side_names=self.prj.side_names(),
        )

    def _boi_edited_in_viewport(self, _name: str) -> None:
        """A gizmo interaction changed a BOI in place: the project is modified now."""
        self.prj.dirty = True
        self.p_dom.refresh("bois-values")
        self._title()

    def _refresh_bois(self) -> None:
        if self.prj.full is None:
            return
        self.viewport.set_bois(self.prj.bois, self.prj.offset, self.prj.boi_selected, gizmo=self.p_dom.gizmo.isChecked())
        page = PAGES[self.nav.currentRow()] if self.nav.currentRow() >= 0 else ""
        self.viewport.set_overlays(
            domain=self.act_domain.isChecked() and page not in ("Geometry", "Waterline"),
            bois=page in ("Domain & BOI", "Mesh"),
        )

    def _refresh_propeller(self, force: bool = False) -> None:
        if not force and not self._propeller_wanted():
            self._prop_stale = True
            self.viewport.set_propeller_visible(False)
            return
        self._prop_stale = False
        disks = self.prj.propeller_disks()
        disk = disks[0] if disks else None
        self.viewport.show_propeller_disk(disk, self.prj.offset, visible=self._propeller_wanted(), others=disks[1:])

    def _refresh_face_colors(self) -> None:
        colors = {}
        palette = theme.VIEW["groups"]
        for i, (_g, idx) in enumerate(self.prj.hull_groups.items()):
            for k in idx:
                colors[k] = palette[i % len(palette)]
        self.viewport.set_face_colors(colors)

    def _status(self) -> None:
        p = self.prj
        if p.hyd:
            h = p.hyd
            self.status_lab.setText(
                f"LWL {h.LWL:.3f} m  ·  T {h.T:.4f} m  ·  Δ {h.DISP/1000:.4g} t  ·  WSA {h.WSA:.4g} m²  ·  CB {h.CB:.3f}  ·  "
                f"V {p.speed_ms:.3f} m/s  ·  Fn {p.froude:.3f}  ·  Re {p.reynolds:.2e}  ·  {p.symmetry_mode} domain  ·  "
                f"BOIs {len([b for b in p.bois if b.enabled])}"
                + (f"  ·  sweep {len(p.sweep_speeds())} speeds" if p.sweep_speeds() else "")
            )
        else:
            self.status_lab.setText(p.hyd_error or "no hull loaded")

    def _wl_dragging(self, z: float) -> None:
        if self._locked:
            return
        self._wl_pending = z
        self.prj.z_wl = z
        self._wl_timer.start()

    def _wl_released(self, z: float) -> None:
        if self._locked:
            return
        self._wl_timer.stop()
        self.prj.set_waterline_z(z, final=True)

    def _face_picked(self, ent) -> None:
        self.p_bnd.show_entity(ent)
        if ent is not None:
            more = len(self.viewport.pick_candidates)
            self.log(f"picked {ent.kind} {ent.name}" + (f" (click again to cycle through {more} faces here)" if more > 1 else ""))
            if PAGES[self.nav.currentRow()] not in ("Boundaries", "Domain & BOI"):
                self.nav.setCurrentRow(PAGES.index("Boundaries"))

    def _select_from_list(self, kind: str, key) -> None:
        if kind == "domain":
            ent = self.viewport.domain_entities.get(key)
        else:
            ent = next((e for e in self.viewport.hull_entities if e.key == key), None)
        self.viewport.select_entity(ent)
        self.p_bnd.show_entity(ent)

    def _show_yplus(self, path) -> None:
        if not path:
            self.viewport.clear_hull_scalars()
            return
        info = self.viewport.show_hull_scalars(path, self.prj.offset, mirror=not self.prj.full_domain)
        if info:
            self.log(f"hull coloured by y+ ({info['n']} faces, {info['min']:.1f} .. {info['max']:.1f})")
        else:
            self.log(f"could not display {path}")

    def _show_wake(self, path) -> None:
        disks = self.prj.propeller_disks()
        disk = disks[0] if disks else None
        self._wake_on = bool(path)
        self.viewport.show_propeller_disk(disk, self.prj.offset, values_path=path, visible=bool(path) or self._propeller_wanted(), others=disks[1:])
        if path:
            self.log("propeller disk coloured by u/V")

    def _show_field(self, path, name: str) -> None:
        if not path:
            self.viewport.clear_hull_scalars()
            self.log("no CFD hull surface found: run the post stage (post/hull_fields.vtp)")
            return
        info = self.viewport.show_hull_scalars(path, self.prj.offset, name=name, log_scale=(name in ("yplus", "y+")), mirror=not self.prj.full_domain)
        if info:
            self.log(f"CFD hull surface coloured by {name} ({info['n']} faces, {info['min']:.4g} .. {info['max']:.4g})")
        else:
            self.log(f"could not display {name} from {path}")

    def _show_flow_streamlines(self, d) -> None:
        """The flow card's streamlines in the 3-D view (None hides them)."""
        info = self.viewport.show_flow_streamlines(d, self.prj.offset)
        if info:
            self.log(f"streamlines in the 3-D view: {info['lines']} lines, coloured by u/V")

    def _show_flow_vectors(self, d) -> None:
        """The flow card's in-plane arrows of the plane shown, in the 3-D view (None hides them)."""
        info = self.viewport.show_flow_vectors(d, self.prj.offset)
        if info:
            self.log(f"arrows in the 3-D view: {info['arrows']}" + (f" at {info['label']}" if info.get("label") else ""))

    def _show_free_surface(self, path) -> None:
        if not path:
            self.viewport.clear_cfd_free_surface()
            self.viewport.clear_hull_scalars()
            return
        info = self.viewport.show_cfd_free_surface(path, self.prj.offset, mirror=not self.prj.full_domain)
        if info:
            self.log(f"CFD free surface shown ({info['n']} points, elevation {info['min']:+.4f} .. {info['max']:+.4f} m)")
        else:
            self.log(f"could not display the free surface from {path}")

    def _show_mesh(self, groups) -> bool:
        """Draw surfaces of the generated mesh (hull, centre plane, still-water plane) in the 3-D view."""
        from hullres import meshview

        groups = list(groups or [])
        mf = meshview.mesh_file_of(self._work_dir())
        if mf is None:
            self.viewport.clear_mesh()
            self.p_mesh.set_mesh_view("No mesh in the output folder yet: generate it first.", False)
            self.log("no mesh to show yet: generate the mesh first")
            return False
        if not groups:
            self._hide_mesh()
            self.p_mesh.set_mesh_view("Nothing is ticked: tick what should be drawn.", False)
            return False
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            data = meshview.read_surfaces(mf["file"], groups, mf["unit"])
        except meshview.MeshFileError as exc:
            self.p_mesh.set_mesh_view(f"The mesh could not be read: {exc}", False)
            self.log(f"mesh not shown: {exc}")
            return False
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if not data["groups"]:
            self._hide_mesh()
            self.p_mesh.set_mesh_view("None of the ticked surfaces is in this mesh (a full domain has no centre plane).", False)
            return False
        first = not self.viewport.mesh_shown
        self.viewport.show_mesh(data, self.prj.offset)
        missing = [g for g in groups if g not in data["groups"]]
        text = meshview.describe(data)
        self.p_mesh.set_mesh_view("Shown: " + text + "." + (" Not in this mesh: " + ", ".join(missing) + "." if missing else ""), True)
        self.log(f"mesh shown from {mf['file'].name}: {text}")
        if first:
            self.fit_hull()
        return True

    def _refresh_mesh_note(self) -> None:
        """Say on the Mesh page whether the output folder holds a mesh that can be looked at."""
        from hullres import meshview

        mf = meshview.mesh_file_of(self._work_dir())
        if mf is None:
            self.p_mesh.set_mesh_view("No mesh in the output folder yet: generate it first.", False)
            return
        self.p_mesh.show_mesh_manifest(self._work_dir() / "mesh" / "mesh_manifest.json")
        cells = f" ({int(mf['cells']):,} cells)" if mf.get("cells") else ""
        self.p_mesh.set_mesh_view(f"A mesh is in the output folder{cells}: 'Show the mesh' draws it in the 3-D view.", False)

    def _hide_mesh(self) -> None:
        self.viewport.clear_mesh()
        self.p_mesh.set_mesh_view("The mesh is hidden. 'Show the mesh' draws it again.", False)

    def _show_designed_rotor_3d(self, res, scalar_mode: str, pitch_deg: float, use_unloaded: bool) -> None:
        """Render the synthesized 3D propeller blades + hub + physics overlays in the stern aperture."""
        if res is None:
            return
        ov = self.p_blade.overlay_state() if hasattr(self.p_blade, "overlay_state") else {}
        preview_geom = ov.get("preview_geom")
        if preview_geom is not None:
            geom = preview_geom
        else:
            geom = res.geometry_unloaded if (use_unloaded and res.geometry_unloaded is not None) else res.geometry_running
        bem = res.bem3d_steady or {}
        st = res.strength or {}
        cp_rad = np.asarray(bem["cp_min_radial"], dtype=float) if bem.get("cp_min_radial") is not None else None
        vm_rad = np.asarray(st["von_mises_radial_MPa"], dtype=float) if st.get("von_mises_radial_MPa") is not None else None
        dp_rad = np.asarray(st["disp_radial_mm"], dtype=float) if st.get("disp_radial_mm") is not None else None
        if preview_geom is not None and len(geom.stations) >= 2:
            xr_g = np.array([float(s.r_over_R) for s in geom.stations], dtype=float)
            xr_src = np.array([float(s.r_over_R) for s in res.geometry_running.stations], dtype=float)
            if cp_rad is not None and len(cp_rad) == len(xr_src) and len(cp_rad) != len(xr_g):
                cp_rad = np.interp(xr_g, xr_src, cp_rad)
            if vm_rad is not None and len(vm_rad) == len(xr_src) and len(vm_rad) != len(xr_g):
                vm_rad = np.interp(xr_g, xr_src, vm_rad)
            if dp_rad is not None and len(dp_rad) == len(xr_src) and len(dp_rad) != len(xr_g):
                dp_rad = np.interp(xr_g, xr_src, dp_rad)
        twin = int(res.spec.n_propellers) >= 2

        view_scale = 1.0
        mc = getattr(self.p_blade, "_model_disk_cfd", None)
        if self.prj.full is not None:
            if float(geom.D_m) > 1.5 * float(self.prj.T):
                view_scale = max(float(getattr(self.p_blade, "_design_scale", 1.0) or 1.0), 1.0)
                if view_scale <= 1.0 + 1e-6:
                    try:
                        from hullres import tank

                        x_ext = tank.extrapolation(self.prj.cfg)
                        if x_ext.get("enabled") and float(x_ext.get("scale") or 1.0) > 1.0:
                            view_scale = float(x_ext["scale"])
                    except Exception:
                        pass
            if mc is None:
                d_auto = self.prj.propeller_disk()
                if d_auto is not None:
                    mc = [float(d_auto.x), float(d_auto.y), float(d_auto.z)]
            if twin and (mc is None or abs(float(mc[1])) < 1e-6):
                dc_s = np.asarray(geom.disk_center_cfd_m, dtype=float) / max(view_scale, 1.0)
                if mc is None:
                    mc = dc_s.tolist()
                else:
                    mc = [float(mc[0]), float(dc_s[1]) if abs(float(dc_s[1])) > 1e-6 else 0.85 * float(geom.D_m) / max(view_scale, 1.0), float(mc[2])]

        self.viewport.show_designed_propeller(
            geom,
            self.prj.offset,
            scalar_mode=scalar_mode,
            pitch_preview_deg=pitch_deg,
            station_cp=cp_rad,
            station_vm_mpa=vm_rad,
            station_disp_mm=dp_rad,
            twin_mirror_y=twin,
            view_scale=view_scale,
            model_disk_cfd=np.asarray(mc, dtype=float) if mc is not None else None,
            nozzle_spec=getattr(res.spec, "nozzle", None),
            esd_spec=getattr(res.spec, "esd", None),
            cavitation_urn=getattr(res, "cavitation_urn", None),
            bem_steady=bem,
            show_cavity_3d=bool(ov.get("show_cavity_3d", True)),
            show_vortices_3d=bool(ov.get("show_vortices_3d", True)),
            show_nozzle_esd_3d=bool(ov.get("show_nozzle_esd_3d", True)),
        )
